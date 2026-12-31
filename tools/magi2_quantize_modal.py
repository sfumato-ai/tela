#!/usr/bin/env python3
"""Modal streaming calibration + mixed-precision EXL3 / Dynamic-NVFP4 quantizer for 482B MAGI-2.

1:1 synchronized with `native/src/models/magi2/quant_plan.cpp`,
`native/src/models/common/checkpoint.cpp:validate_exl3_module()`, and
`native/src/models/magi2/dit_weights.cpp`.

Offline CPU dry-run (zero Modal/GPU dependencies):
    python3 tools/magi2_quantize_modal.py --profile ud-exl3-2.5 --dry-run

Local 24 GB GPU streaming ($0, < 8 GB peak VRAM, < 60 GB peak disk with --delete-src-shard):
    python3 tools/magi2_quantize_modal.py --local --profile ud-exl3-2.5 \
        --hf-src-repo sand-ai/MAGI-2 --out-dir /mnt/stash4t/models/magi2/ud-exl3-2.5 --delete-src-shard

Optional Modal run (defaults to cheap L40S, override with --gpu):
    modal run tools/magi2_quantize_modal.py --profile ud-exl3-2.5 --gpu L40S --out-repo sfumato-ai/MAGI-2-UD-EXL3-2.5
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None

# 482B MAGI-2 architecture constants (mirroring native/src/models/magi2/config.h).
NUM_LAYERS = 40
MM_LAYERS: tuple[int, ...] = (0, 1, 38, 39)
MOE_FIRST_LAYER = 2
MOE_LAST_LAYER = 37
MOE_LAYERS: tuple[int, ...] = tuple(range(MOE_FIRST_LAYER, MOE_LAST_LAYER + 1))
OUTER_MOE_LAYERS: frozenset[int] = frozenset({2, 3, 4, 5, 34, 35, 36, 37})

HIDDEN_SIZE = 6144
NUM_HEADS_Q = 64
NUM_HEADS_KV = 8
HEAD_DIM = 128
MHC_STREAMS = 4
MHC_HIDDEN = HIDDEN_SIZE * MHC_STREAMS  # 24576
MOE_HEADS = 16
MOE_EXPERTS = 256
TOTAL_EXPERTS = MOE_HEADS * MOE_EXPERTS  # 4096
MOE_D_HEAD = 512
EXPERT_INTERMEDIATE = 2048
SHARED_INTERMEDIATE = 2048
MM_INTERMEDIATE = 16384
VIDEO_CH = 48
AUDIO_CH = 64
TEXT_DIM = 5120
SHARD_COUNT = 41
MAX_HESSIAN_BYTES = 8 * (1 << 30)  # 8 GiB cap matching quant_plan.h::k_max_hessian_bytes

DEFAULT_HF_SRC_REPO = "sand-ai/MAGI-2"
DEFAULT_MODAL_HF_SECRET = "huggingface-secret"
CALIBRATION_SUITE_REPO = "sfumato-ai/tela-calibration-suite"
CALIBRATION_SUITE_FAMILY = "families/magi2"
CALIBRATION_SUITE_REV = "4e813d19c7c54674d7aa37dc80933f427682aae0"

PROFILES: tuple[str, ...] = (
    "ud-exl3-3.0",
    "ud-exl3-2.5",
    "ud-exl3-2.0",
    "dynamic-nvfp4",
    "int8-convrot",
)

_PROFILE_ALIASES: dict[str, str] = {
    "int8-convrot": "int8-convrot",
    "int8_convrot": "int8-convrot",
    "dynamic-nvfp4": "dynamic-nvfp4",
    "dynamic_nvfp4": "dynamic-nvfp4",
    "nvfp4": "dynamic-nvfp4",
    "ud-exl3-3.0": "ud-exl3-3.0",
    "ud_exl3_3_0": "ud-exl3-3.0",
    "exl3-3.0": "ud-exl3-3.0",
    "ud-exl3-2.5": "ud-exl3-2.5",
    "ud_exl3_2_5": "ud-exl3-2.5",
    "exl3-2.5": "ud-exl3-2.5",
    "ud-exl3-2.0": "ud-exl3-2.0",
    "ud_exl3_2_0": "ud-exl3-2.0",
    "exl3-2.0": "ud-exl3-2.0",
    "w4a8-convrot": "w4a8-convrot",
    "w4a8_convrot": "w4a8-convrot",
}

# Master Spec §5.D held-out parity gate thresholds (dual sm_89 + sm_120a).
PARITY_GATES: dict[str, dict[str, float]] = {
    "int8-convrot": {
        "min_layer_cos": 0.998,
        "v_video_cos": 0.997,
        "v_video_psnr_db": 30.0,
        "v_audio_cos": 0.997,
        "v_audio_psnr_db": 30.0,
        "rgb_psnr_db": 28.0,
        "audio_rms_dbfs": -60.0,
        "audio_comb_40hz_db": 1.5,
    },
    "w4a8-convrot": {
        "min_layer_cos": 0.997,
        "v_video_cos": 0.996,
        "v_video_psnr_db": 28.0,
        "v_audio_cos": 0.996,
        "v_audio_psnr_db": 28.0,
        "rgb_psnr_db": 26.0,
        "audio_rms_dbfs": -60.0,
        "audio_comb_40hz_db": 1.5,
    },
    "dynamic-nvfp4": {
        "min_layer_cos": 0.997,
        "v_video_cos": 0.996,
        "v_video_psnr_db": 28.0,
        "v_audio_cos": 0.996,
        "v_audio_psnr_db": 28.0,
        "rgb_psnr_db": 26.0,
        "audio_rms_dbfs": -60.0,
        "audio_comb_40hz_db": 1.5,
    },
    "ud-exl3-3.0": {
        "min_layer_cos": 0.996,
        "v_video_cos": 0.996,
        "v_video_psnr_db": 28.0,
        "v_audio_cos": 0.995,
        "v_audio_psnr_db": 27.5,
        "rgb_psnr_db": 26.0,
        "audio_rms_dbfs": -60.0,
        "audio_comb_40hz_db": 1.5,
    },
    "ud-exl3-2.5": {
        "min_layer_cos": 0.995,
        "v_video_cos": 0.995,
        "v_video_psnr_db": 27.0,
        "v_audio_cos": 0.994,
        "v_audio_psnr_db": 27.0,
        "rgb_psnr_db": 26.0,
        "audio_rms_dbfs": -60.0,
        "audio_comb_40hz_db": 1.5,
    },
    "ud-exl3-2.0": {
        "min_layer_cos": 0.990,
        "v_video_cos": 0.990,
        "v_video_psnr_db": 24.0,
        "v_audio_cos": 0.990,
        "v_audio_psnr_db": 24.0,
        "rgb_psnr_db": 24.0,
        "audio_rms_dbfs": -60.0,
        "audio_comb_40hz_db": 1.5,
    },
}

_BPW_OF: dict[str, float] = {
    "bf16": 16.0,
    "int8_convrot": 8.24,
    "nvfp4": 4.50,
    "exl3_2b": 2.0,
    "exl3_3b": 3.0,
    "exl3_4b": 4.0,
}

_EXL3_BITS_OF: dict[str, int] = {
    "exl3_2b": 2,
    "exl3_3b": 3,
    "exl3_4b": 4,
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shard: str
    shape: tuple[int, ...]
    precision: str
    raw_params: int
    quant_bytes: int
    exl3_bits: int


@dataclass(frozen=True)
class LayerBitmapRow:
    layer: int
    kind: str  # "mm" | "moe_outer" | "moe_inner"
    shard: str
    dense_precision: str
    w_gate_up: str
    w_down: str
    w13_bits: int
    w2_bits: int
    shard_bytes: int


def parse_quant_profile(name: str, *, allow_w4a8: bool = False) -> str:
    norm = _PROFILE_ALIASES.get(name.strip().lower())
    if norm is None or (norm == "w4a8-convrot" and not allow_w4a8):
        valid = ", ".join((*PROFILES, "w4a8-convrot") if allow_w4a8 else PROFILES)
        raise ValueError(f"unknown MAGI-2 quant profile {name!r} (expected one of: {valid})")
    return norm


def parse_layer_index(tensor_name: str) -> int:
    pfx = "block.layers."
    if not tensor_name.startswith(pfx):
        return -1
    rest = tensor_name[len(pfx) :]
    dot = rest.find(".")
    if dot <= 0:
        return -1
    head = rest[:dot]
    return int(head) if head.isdigit() else -1


def is_outer_moe_layer(layer: int) -> bool:
    return (2 <= layer <= 5) or (34 <= layer <= 37)


def exl3_bits_of(precision: str) -> int:
    return _EXL3_BITS_OF.get(precision, 0)


def classify_tensor(tensor_name: str, profile: str) -> str:
    """1:1 mirror of tela::models::magi2::classify_tensor() in quant_plan.cpp."""
    prof = parse_quant_profile(profile)
    if tensor_name.startswith(("pre_adapter.", "post_adapter.")):
        return "bf16"
    if (
        ".mhc_attn." in tensor_name
        or ".mhc_mlp." in tensor_name
        or ".router." in tensor_name
        or tensor_name.endswith(".sinks")
        or ".attention.linear_g." in tensor_name
        or "_norm." in tensor_name
    ):
        return "bf16"

    layer = parse_layer_index(tensor_name)
    outer = is_outer_moe_layer(layer)

    if tensor_name.endswith(".mlp.moe_mlp.W_gate_up"):
        if prof == "int8-convrot":
            return "int8_convrot"
        if prof == "dynamic-nvfp4":
            return "nvfp4"
        if prof == "ud-exl3-3.0":
            return "exl3_3b"
        if prof == "ud-exl3-2.5":
            return "exl3_3b" if outer else "exl3_2b"
        if prof == "ud-exl3-2.0":
            return "exl3_2b"
    if tensor_name.endswith(".mlp.moe_mlp.W_down"):
        if prof == "int8-convrot":
            return "int8_convrot"
        if prof == "dynamic-nvfp4":
            return "nvfp4"
        if prof in ("ud-exl3-3.0", "ud-exl3-2.5"):
            return "exl3_4b" if outer else "exl3_3b"
        if prof == "ud-exl3-2.0":
            return "exl3_3b" if outer else "exl3_2b"

    if any(
        tok in tensor_name
        for tok in (
            ".attention.linear_",
            ".mlp.gate_up_proj",
            ".mlp.down_proj",
            ".mlp.split_linear",
            ".mlp.merge_linear",
            ".mlp.shared_",
            ".mlp.modality_",
        )
    ):
        return "int8_convrot"

    raise ValueError(f"magi2 quant_plan: unrecognized tensor name: {tensor_name}")


def canonical_856_tensors() -> list[tuple[str, str, tuple[int, ...]]]:
    """Return all 856 canonical 482B tensors as (name, shard_filename, bf16_shape)."""
    shard1 = f"model-00001-of-{SHARD_COUNT:05d}.safetensors"
    out: list[tuple[str, str, tuple[int, ...]]] = [
        ("pre_adapter.audio_embedder.bias", shard1, (MHC_HIDDEN,)),
        ("pre_adapter.audio_embedder.weight", shard1, (MHC_HIDDEN, AUDIO_CH)),
        ("pre_adapter.text_embedder.bias", shard1, (MHC_HIDDEN,)),
        ("pre_adapter.text_embedder.weight", shard1, (MHC_HIDDEN, TEXT_DIM)),
        ("pre_adapter.video_embedder.bias", shard1, (MHC_HIDDEN,)),
        ("pre_adapter.video_embedder.weight", shard1, (MHC_HIDDEN, VIDEO_CH)),
        ("post_adapter.final_linear_audio.weight", shard1, (AUDIO_CH, MHC_HIDDEN)),
        ("post_adapter.final_linear_video.weight", shard1, (VIDEO_CH, MHC_HIDDEN)),
    ]

    q_dim = NUM_HEADS_Q * HEAD_DIM  # 8192
    qkv_dim = (NUM_HEADS_Q + 2 * NUM_HEADS_KV) * HEAD_DIM  # 10240
    mhc_out = MHC_STREAMS * MHC_STREAMS + 2 * MHC_STREAMS  # 24

    for layer in range(NUM_LAYERS):
        shard = f"model-{layer + 2:05d}-of-{SHARD_COUNT:05d}.safetensors"
        p = f"block.layers.{layer}."
        is_moe = MOE_FIRST_LAYER <= layer <= MOE_LAST_LAYER
        mod = 1 if is_moe else 3
        out.extend(
            [
                (p + "attention.k_norm.weight", shard, (mod * HEAD_DIM,)),
                (p + "attention.linear_g.weight", shard, (mod * NUM_HEADS_Q, HIDDEN_SIZE)),
                (p + "attention.linear_proj.weight", shard, (mod * HIDDEN_SIZE, q_dim)),
                (p + "attention.linear_qkv.weight", shard, (mod * qkv_dim, HIDDEN_SIZE)),
                (p + "attention.pre_norm.weight", shard, (mod * HIDDEN_SIZE,)),
                (p + "attention.q_norm.weight", shard, (mod * HEAD_DIM,)),
                (p + "attention.sinks", shard, (NUM_HEADS_Q,)),
                (p + "mhc_attn.bias", shard, (mhc_out,)),
                (p + "mhc_attn.proj.weight", shard, (mod * mhc_out, MHC_HIDDEN)),
                (p + "mhc_mlp.bias", shard, (mhc_out,)),
                (p + "mhc_mlp.proj.weight", shard, (mod * mhc_out, MHC_HIDDEN)),
                (p + "mlp.pre_norm.weight", shard, (3 * HIDDEN_SIZE,)),
            ]
        )
        if is_moe:
            out.extend(
                [
                    (p + "mlp.merge_linear.weight", shard, (HIDDEN_SIZE, MOE_HEADS * MOE_D_HEAD)),
                    (p + "mlp.modality_down_proj.weight", shard, (3 * HIDDEN_SIZE, SHARED_INTERMEDIATE)),
                    (p + "mlp.modality_gate_up_proj.weight", shard, (3 * 2 * SHARED_INTERMEDIATE, HIDDEN_SIZE)),
                    (p + "mlp.moe_mlp.W_down", shard, (TOTAL_EXPERTS, MOE_D_HEAD, EXPERT_INTERMEDIATE)),
                    (p + "mlp.moe_mlp.W_gate_up", shard, (TOTAL_EXPERTS, 2 * EXPERT_INTERMEDIATE, MOE_D_HEAD)),
                    (p + "mlp.moe_mlp.router.expert_bias", shard, (TOTAL_EXPERTS,)),
                    (p + "mlp.moe_mlp.router.weight", shard, (TOTAL_EXPERTS, MOE_D_HEAD)),
                    (p + "mlp.shared_down_proj.weight", shard, (HIDDEN_SIZE, SHARED_INTERMEDIATE)),
                    (p + "mlp.shared_gate_up_proj.weight", shard, (2 * SHARED_INTERMEDIATE, HIDDEN_SIZE)),
                    (p + "mlp.split_linear.weight", shard, (MOE_HEADS * MOE_D_HEAD, HIDDEN_SIZE)),
                ]
            )
        else:
            out.extend(
                [
                    (p + "mlp.down_proj.weight", shard, (3 * HIDDEN_SIZE, MM_INTERMEDIATE)),
                    (p + "mlp.gate_up_proj.weight", shard, (3 * 2 * MM_INTERMEDIATE, HIDDEN_SIZE)),
                ]
            )
    return out


def estimate_hessian_bytes() -> int:
    """1:1 mirror of tela::models::magi2::estimate_hessian_bytes() in quant_plan.cpp."""
    convrot_group = 256
    av_groups = 2

    def convrot_tri_bytes(dim: int) -> int:
        blk = min(dim, convrot_group)
        nblk = (dim + blk - 1) // blk
        return nblk * ((blk * (blk + 1)) // 2) * 4

    q_dim = NUM_HEADS_Q * HEAD_DIM
    split_merge = MOE_HEADS * MOE_D_HEAD
    moe_layers = MOE_LAST_LAYER - MOE_FIRST_LAYER + 1
    gram_elems = (MOE_D_HEAD * (MOE_D_HEAD + 1)) // 2 + (EXPERT_INTERMEDIATE * (EXPERT_INTERMEDIATE + 1)) // 2
    gram_bytes = moe_layers * MOE_HEADS * gram_elems * 4
    diag_bytes = moe_layers * MOE_HEADS * MOE_EXPERTS * (MOE_D_HEAD + EXPERT_INTERMEDIATE) * 4
    attn_dense_bytes = NUM_LAYERS * av_groups * (convrot_tri_bytes(HIDDEN_SIZE) + convrot_tri_bytes(q_dim))
    mm_dense_bytes = len(MM_LAYERS) * av_groups * (convrot_tri_bytes(HIDDEN_SIZE) + convrot_tri_bytes(MM_INTERMEDIATE))
    moe_dense_bytes = moe_layers * av_groups * (
        convrot_tri_bytes(HIDDEN_SIZE)
        + convrot_tri_bytes(split_merge)
        + convrot_tri_bytes(HIDDEN_SIZE)
        + convrot_tri_bytes(SHARED_INTERMEDIATE)
        + convrot_tri_bytes(HIDDEN_SIZE)
        + convrot_tri_bytes(SHARED_INTERMEDIATE)
    )
    return gram_bytes + diag_bytes + attn_dense_bytes + mm_dense_bytes + moe_dense_bytes


def _comfy_quant_payload(precision: str, shape: tuple[int, ...]) -> dict[str, Any]:
    if precision == "int8_convrot":
        payload: dict[str, Any] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    elif precision == "nvfp4":
        payload = {"format": "nvfp4", "group_size": 16}
    else:
        raise ValueError(f"unsupported comfy_quant precision {precision!r}")
    if len(shape) == 3:
        payload["num_experts"] = int(shape[0])
    return payload


def estimate_tensor_quant_bytes(shape: tuple[int, ...], precision: str) -> int:
    """Exact byte size emitted for a single tensor under the chosen precision."""
    numel = math.prod(shape)
    if precision == "bf16":
        # Adapters, norms, sinks, mHC, linear_g, and routers are stored as F32 in MAGI-2 checkpoints.
        return numel * 4
    if precision == "int8_convrot":
        rows = shape[0] * shape[1] if len(shape) == 3 else shape[0]
        comfy_meta = len(_comfy_quant_u8_bytes(_comfy_quant_payload("int8_convrot", shape)))
        return numel + rows * 4 + comfy_meta
    if precision == "nvfp4":
        cols = shape[-1]
        if cols % 16 != 0:
            raise ValueError(f"nvfp4 requires K % 16 == 0, got shape={shape}")
        rows = numel // cols
        scale2_count = shape[0] if len(shape) == 3 else 1
        comfy_meta = len(_comfy_quant_u8_bytes(_comfy_quant_payload("nvfp4", shape)))
        return (numel // 2) + rows * (cols // 16) + scale2_count * 4 + comfy_meta
    if precision in _EXL3_BITS_OF:
        bits = _EXL3_BITS_OF[precision]
        if len(shape) != 3:
            raise ValueError(f"EXL3 MoE requires 3D [H*E, N, K], got shape={shape}")
        experts, rows, cols = shape
        if rows % 128 != 0 or cols % 128 != 0:
            raise ValueError(f"EXL3 trellis requires N,K % 128 == 0, got shape={shape}")
        # .trellis I16 [H*E, K/16, N/16, bits*16] + .suh F16 [H*E, K] + .svh F16 [H*E, N]
        trellis_bytes = experts * (cols // 16) * (rows // 16) * (bits * 16) * 2
        suh_bytes = experts * cols * 2
        svh_bytes = experts * rows * 2
        return trellis_bytes + suh_bytes + svh_bytes
    raise ValueError(f"unsupported precision {precision!r}")


def build_quant_plan(profile: str) -> dict[str, Any]:
    """Build and audit the full 40-layer / 41-shard / 856-tensor quantization plan (pure CPU)."""
    prof = parse_quant_profile(profile)
    specs: list[TensorSpec] = []
    shard_bytes: dict[str, int] = {}
    shard_tensors: dict[str, int] = {}

    critical_bf16 = 0
    dense_int8_convrot = 0
    moe_w13 = 0
    moe_w2 = 0
    weighted_bits = 0.0
    total_weight = 0.0
    total_params = 0
    non_moe_params = 0
    moe_params = 0
    layer_moe_prec: dict[int, dict[str, str]] = {}

    for name, shard, shape in canonical_856_tensors():
        prec = classify_tensor(name, prof)
        params = math.prod(shape)
        qbytes = estimate_tensor_quant_bytes(shape, prec)
        bits = exl3_bits_of(prec)
        specs.append(TensorSpec(name, shard, shape, prec, params, qbytes, bits))
        shard_bytes[shard] = shard_bytes.get(shard, 0) + qbytes
        shard_tensors[shard] = shard_tensors.get(shard, 0) + 1
        total_params += params

        if name.endswith(".mlp.moe_mlp.W_gate_up"):
            moe_w13 += 1
            moe_params += params
            weighted_bits += 2.0 * _BPW_OF[prec]
            total_weight += 2.0
            layer_moe_prec.setdefault(parse_layer_index(name), {})["W_gate_up"] = prec
        elif name.endswith(".mlp.moe_mlp.W_down"):
            moe_w2 += 1
            moe_params += params
            weighted_bits += 1.0 * _BPW_OF[prec]
            total_weight += 1.0
            layer_moe_prec.setdefault(parse_layer_index(name), {})["W_down"] = prec
        elif prec == "bf16":
            critical_bf16 += 1
            non_moe_params += params
        else:
            dense_int8_convrot += 1
            non_moe_params += params

    # Schema & safety invariants (fail closed).
    if len(specs) != 856:
        raise RuntimeError(f"expected 856 canonical tensors, got {len(specs)}")
    if critical_bf16 != 480 or dense_int8_convrot != 304 or moe_w13 != 36 or moe_w2 != 36:
        raise RuntimeError(
            f"unexpected tensor partition: bf16={critical_bf16} dense={dense_int8_convrot} w13={moe_w13} w2={moe_w2}"
        )
    hessian_bytes = estimate_hessian_bytes()
    if hessian_bytes > MAX_HESSIAN_BYTES:
        raise RuntimeError(f"bounded Hessian {hessian_bytes} exceeds cap {MAX_HESSIAN_BYTES}")

    layer_rows: list[LayerBitmapRow] = []
    for layer in range(NUM_LAYERS):
        shard = f"model-{layer + 2:05d}-of-{SHARD_COUNT:05d}.safetensors"
        if MOE_FIRST_LAYER <= layer <= MOE_LAST_LAYER:
            w13_p = layer_moe_prec[layer]["W_gate_up"]
            w2_p = layer_moe_prec[layer]["W_down"]
            w13_b, w2_b = exl3_bits_of(w13_p), exl3_bits_of(w2_p)
            if w13_b and w2_b and w2_b < w13_b:
                raise RuntimeError(f"layer {layer}: K(W_down)={w2_b} < K(W_gate_up)={w13_b}")
            kind = "moe_outer" if is_outer_moe_layer(layer) else "moe_inner"
            layer_rows.append(LayerBitmapRow(layer, kind, shard, "int8_convrot", w13_p, w2_p, w13_b, w2_b, shard_bytes[shard]))
        else:
            layer_rows.append(LayerBitmapRow(layer, "mm", shard, "int8_convrot", "-", "-", 0, 0, shard_bytes[shard]))

    total_quant_bytes = sum(shard_bytes.values())
    avg_moe_bpw = weighted_bits / total_weight if total_weight > 0.0 else 0.0

    return {
        "profile": prof,
        "schema_version": 1,
        "num_layers": NUM_LAYERS,
        "shard_count": SHARD_COUNT,
        "total_tensors": len(specs),
        "critical_bf16": critical_bf16,
        "dense_int8_convrot": dense_int8_convrot,
        "moe_w13": moe_w13,
        "moe_w2": moe_w2,
        "total_params": total_params,
        "non_moe_param_pct": round(100.0 * non_moe_params / float(total_params), 2),
        "moe_param_pct": round(100.0 * moe_params / float(total_params), 2),
        "avg_moe_bpw": round(avg_moe_bpw, 4),
        "hessian_bytes": hessian_bytes,
        "hessian_gb": round(hessian_bytes / 1e9, 2),
        "total_quant_bytes": total_quant_bytes,
        "total_quant_gb": round(total_quant_bytes / 1e9, 2),
        "total_quant_gib": round(total_quant_bytes / float(1 << 30), 2),
        "shards": [
            {
                "filename": fname,
                "tensor_count": shard_tensors[fname],
                "bytes": shard_bytes[fname],
                "gb": round(shard_bytes[fname] / 1e9, 3),
            }
            for fname in sorted(shard_bytes)
        ],
        "layers": [asdict(r) for r in layer_rows],
        "parity_gate": PARITY_GATES[prof],
        "calibration_suite": {
            "repo": CALIBRATION_SUITE_REPO,
            "family": CALIBRATION_SUITE_FAMILY,
            "rev": CALIBRATION_SUITE_REV,
        },
    }


def format_dry_run_plan(plan: dict[str, Any]) -> str:
    lines = [
        f"[magi2_quantize_modal] profile={plan['profile']} (DRY-RUN PLAN)",
        f"  tensors      : {plan['total_tensors']} "
        f"(bf16_critical={plan['critical_bf16']}, dense_int8_convrot={plan['dense_int8_convrot']}, "
        f"moe_w13={plan['moe_w13']}, moe_w2={plan['moe_w2']})",
        f"  params       : {plan['total_params'] / 1e9:.2f}B "
        f"(non-MoE={plan['non_moe_param_pct']:.2f}%, MoE={plan['moe_param_pct']:.2f}%)",
        f"  avg_moe_bpw  : {plan['avg_moe_bpw']:.3f} bpw",
        f"  hessian_cap  : {plan['hessian_gb']:.2f} GB (cap {MAX_HESSIAN_BYTES / float(1 << 30):.1f} GiB)",
        f"  est_ckpt_size: {plan['total_quant_gb']:.2f} GB ({plan['total_quant_gib']:.2f} GiB) across {plan['shard_count']} shards",
        f"  {'layer':>5} {'kind':<10} {'dense':<13} {'W_gate_up':<13} {'W_down':<13} {'shard_gb':>8}  shard",
    ]
    shard1 = plan["shards"][0]
    lines.append(f"  {'adapt':>5} {'io_bf16':<10} {'bf16':<13} {'-':<13} {'-':<13} {shard1['gb']:>8.3f}  {shard1['filename']}")
    for row in plan["layers"]:
        lines.append(
            f"  {row['layer']:>5} {row['kind']:<10} {row['dense_precision']:<13} "
            f"{row['w_gate_up']:<13} {row['w_down']:<13} {row['shard_bytes'] / 1e9:>8.3f}  {row['shard']}"
        )
    gate = plan["parity_gate"]
    lines.append(
        "  parity_gate  : "
        f"min_layer_cos>={gate['min_layer_cos']} "
        f"video(cos>={gate['v_video_cos']}, psnr>={gate['v_video_psnr_db']}dB) "
        f"audio(cos>={gate['v_audio_cos']}, psnr>={gate['v_audio_psnr_db']}dB) "
        f"rgb_psnr>={gate['rgb_psnr_db']}dB "
        f"rms>={gate['audio_rms_dbfs']}dBFS comb40hz<={gate['audio_comb_40hz_db']}dB"
    )
    return "\n".join(lines)


def verify_parity_gate(profile: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Master Spec §5.D held-out dual-GPU parity gates."""
    prof = parse_quant_profile(profile, allow_w4a8=True)
    gate = PARITY_GATES[prof]
    failures: list[str] = []

    def _req_float(key: str) -> float | None:
        raw = metrics.get(key)
        if raw is None or isinstance(raw, bool):
            failures.append(f"missing required metric '{key}'")
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            failures.append(f"non-numeric metric '{key}': {raw!r}")
            return None
        if not math.isfinite(val):
            failures.append(f"non-finite metric '{key}': {val}")
            return None
        return val

    for key in (
        "min_layer_cos",
        "v_video_cos",
        "v_video_psnr_db",
        "v_audio_cos",
        "v_audio_psnr_db",
        "rgb_psnr_db",
        "audio_rms_dbfs",
    ):
        val = _req_float(key)
        if val is not None and val < gate[key]:
            failures.append(f"{key}={val:.4f} < {gate[key]:.4f}")

    comb = _req_float("audio_comb_40hz_db")
    if comb is not None and comb > gate["audio_comb_40hz_db"]:
        failures.append(f"audio_comb_40hz_db={comb:.3f} > {gate['audio_comb_40hz_db']:.3f}")

    return {
        "profile": prof,
        "passed": not failures,
        "thresholds": dict(gate),
        "metrics": dict(metrics),
        "failures": failures,
    }


def atomic_write_bytes(final_path: Path, data: bytes) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_path.with_name(f"{final_path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(final_path: Path, obj: Any) -> None:
    atomic_write_bytes(final_path, (json.dumps(obj, indent=2) + "\n").encode("utf-8"))


def _comfy_quant_u8_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def load_and_validate_parity_metrics(
    profile: str,
    parity_metrics_json: str | Path | None,
    *,
    out_repo: str | None,
    skip_parity_gate: bool,
) -> dict[str, Any] | None:
    """Load and validate §5.D parity metrics locally BEFORE allocating a GPU worker."""
    if not out_repo or skip_parity_gate:
        return None
    if not parity_metrics_json:
        raise RuntimeError(
            "refusing HF upload without §5.D held-out parity metrics "
            "(pass --parity-metrics-json or --skip-parity-gate)"
        )
    path = Path(parity_metrics_json)
    if not path.is_file():
        raise FileNotFoundError(f"parity metrics JSON not found: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError(f"parity metrics JSON must be an object: {path}")
    gate_res = verify_parity_gate(profile, metrics)
    if not gate_res["passed"]:
        raise RuntimeError(f"§5.D parity gate FAILED for {gate_res['profile']}: {gate_res['failures']}")
    return metrics


# ---------------------------------------------------------------------------
# GPU / Torch / EXL3 Streaming Helpers (imported lazily inside Modal container)
# ---------------------------------------------------------------------------

_MAX_GPU_CHUNK_ELEMS = 16 * 1024 * 1024  # 64 MiB FP32 working-set cap per streaming chunk.


def _build_convrot_h256(torch: Any, device: Any) -> Any:
    """Exact Householder C4^{otimes 4} ConvRot-256 matrix matching native/src/kernels/linear/convrot.cuh."""
    eye4 = torch.eye(4, dtype=torch.float32, device=device)
    h4 = 1.0 - 2.0 * torch.flip(eye4, dims=(1,))
    h16 = torch.kron(h4, h4) * 0.25
    return torch.kron(h16, h16)


def _quantize_int8_convrot_gpu(weight: Any, h256: Any, device: Any, torch: Any) -> dict[str, Any]:
    """Stream-rotate rows by ConvRot-256 along K (<= 64 MiB GPU chunk) and emit INT8 + F32 scale + .comfy_quant."""
    orig_shape = tuple(int(d) for d in weight.shape)
    cols = orig_shape[-1]
    if cols % 256 != 0:
        raise ValueError(f"int8_convrot requires K % 256 == 0, got shape={orig_shape}")
    total_rows = math.prod(orig_shape[:-1])
    w2d = weight.reshape(total_rows, cols)
    q_out = torch.empty((total_rows, cols), dtype=torch.int8, device="cpu")
    scale_out = torch.empty((total_rows,), dtype=torch.float32, device="cpu")
    chunk_rows = max(1, _MAX_GPU_CHUNK_ELEMS // cols)

    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        blk = w2d[start:end].to(device=device, dtype=torch.float32)
        w_rot = torch.matmul(blk.reshape(-1, 256), h256).reshape(end - start, cols)
        max_abs = w_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = (max_abs / 127.0).squeeze(-1).to(torch.float32)
        q = torch.clamp(torch.round(w_rot / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        q_out[start:end].copy_(q.cpu())
        scale_out[start:end].copy_(scale.cpu())

    meta = _comfy_quant_u8_bytes(_comfy_quant_payload("int8_convrot", orig_shape))
    return {
        "weight": q_out.reshape(orig_shape),
        "weight_scale": scale_out.reshape(orig_shape[:-1]),
        "comfy_quant": torch.tensor(list(meta), dtype=torch.uint8),
    }


def _encode_e2m1_nibbles(scaled: Any, torch: Any) -> Any:
    """Bit-exact ties-to-even E2M1 encoding matching native/src/kernels/linear/nvfp4_format.h:67-77."""
    sign = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs()
    code = (
        (mag > 0.25).to(torch.uint8)
        + (mag >= 0.75).to(torch.uint8)
        + (mag > 1.25).to(torch.uint8)
        + (mag >= 1.75).to(torch.uint8)
        + (mag > 2.5).to(torch.uint8)
        + (mag >= 3.5).to(torch.uint8)
        + (mag > 5.0).to(torch.uint8)
    )
    return sign | code


def _quantize_nvfp4_plane(plane_f32: Any, global_scale: Any, torch: Any) -> tuple[Any, Any]:
    """Quantize a 2D [R, K] FP32 chunk into row_major_low_even packed U8 + F8_E4M3 block scales."""
    rows, cols = int(plane_f32.shape[0]), int(plane_f32.shape[1])
    w_grp = plane_f32.reshape(rows, cols // 16, 16)
    grp_max = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    blk_scale_f32 = (grp_max / (6.0 * global_scale)).clamp(max=448.0)
    blk_scale_fp8 = blk_scale_f32.to(torch.float8_e4m3fn)
    eff_scale = (blk_scale_fp8.to(torch.float32) * global_scale).clamp_min(1e-12)
    nib = _encode_e2m1_nibbles(w_grp / eff_scale, torch).reshape(rows, cols // 2, 2)
    # Native tela row_major_low_even packing (nvfp4_format.h:81): low nibble = even K, high nibble = odd K.
    packed = (nib[..., 1] << 4) | nib[..., 0]
    return packed, blk_scale_fp8.squeeze(-1)


def _quantize_nvfp4_gpu(weight: Any, device: Any, torch: Any) -> dict[str, Any]:
    """Stream-quantize 2D or 3D MoE tensor into tela row_major_low_even NVFP4 (<= 64 MiB GPU chunk)."""
    orig_shape = tuple(int(d) for d in weight.shape)
    cols = orig_shape[-1]
    if cols % 16 != 0:
        raise ValueError(f"nvfp4 requires K % 16 == 0, got shape={orig_shape}")

    if len(orig_shape) == 3:
        experts, rows, _ = orig_shape
        w_out = torch.empty((experts, rows, cols // 2), dtype=torch.uint8, device="cpu")
        sc_out = torch.empty((experts, rows, cols // 16), dtype=torch.float8_e4m3fn, device="cpu")
        sc2_out = torch.empty((experts,), dtype=torch.float32, device="cpu")
        chunk_rows = max(1, _MAX_GPU_CHUNK_ELEMS // cols)
        for e in range(experts):
            if rows * cols <= _MAX_GPU_CHUNK_ELEMS:
                plane = weight[e].to(device=device, dtype=torch.float32)
                gmax = plane.abs().amax().clamp_min(1e-12)
                gscale = (gmax / (6.0 * 448.0)).to(torch.float32)
                packed, bscale = _quantize_nvfp4_plane(plane, gscale, torch)
                w_out[e].copy_(packed.cpu())
                sc_out[e].copy_(bscale.cpu())
                sc2_out[e] = gscale.cpu()
            else:
                gmax_val = 1e-12
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    blk = weight[e, r0:r1].to(device=device, dtype=torch.float32)
                    gmax_val = max(gmax_val, float(blk.abs().amax().item()))
                gscale = torch.tensor(gmax_val / (6.0 * 448.0), dtype=torch.float32, device=device)
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    blk = weight[e, r0:r1].to(device=device, dtype=torch.float32)
                    packed, bscale = _quantize_nvfp4_plane(blk, gscale, torch)
                    w_out[e, r0:r1].copy_(packed.cpu())
                    sc_out[e, r0:r1].copy_(bscale.cpu())
                sc2_out[e] = gscale.cpu()
    else:
        rows = math.prod(orig_shape[:-1])
        w2d = weight.reshape(rows, cols)
        w_out_2d = torch.empty((rows, cols // 2), dtype=torch.uint8, device="cpu")
        sc_out_2d = torch.empty((rows, cols // 16), dtype=torch.float8_e4m3fn, device="cpu")
        chunk_rows = max(1, _MAX_GPU_CHUNK_ELEMS // cols)
        gmax_val = 1e-12
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            blk = w2d[r0:r1].to(device=device, dtype=torch.float32)
            gmax_val = max(gmax_val, float(blk.abs().amax().item()))
        gscale = torch.tensor(gmax_val / (6.0 * 448.0), dtype=torch.float32, device=device)
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            blk = w2d[r0:r1].to(device=device, dtype=torch.float32)
            packed, bscale = _quantize_nvfp4_plane(blk, gscale, torch)
            w_out_2d[r0:r1].copy_(packed.cpu())
            sc_out_2d[r0:r1].copy_(bscale.cpu())
        w_out = w_out_2d.reshape(*orig_shape[:-1], cols // 2)
        sc_out = sc_out_2d.reshape(*orig_shape[:-1], cols // 16)
        sc2_out = gscale.reshape(1).cpu()

    meta = _comfy_quant_u8_bytes(_comfy_quant_payload("nvfp4", orig_shape))
    return {
        "weight": w_out,
        "weight_scale": sc_out,
        "weight_scale_2": sc2_out,
        "comfy_quant": torch.tensor(list(meta), dtype=torch.uint8),
    }


def _unpack_head_hessians(tensors: dict[str, Any], torch: Any) -> Any:
    """Load canonical packed upper-tri 'H_tri' [H, D*(D+1)/2] or legacy full 'H' [H, D, D]."""
    if "H_tri" in tensors:
        tri = tensors["H_tri"]
        if tri.ndim != 2:
            raise ValueError(f"expected 2D H_tri [H, D*(D+1)/2], got shape {tuple(tri.shape)}")
        num_heads, packed = int(tri.shape[0]), int(tri.shape[1])
        if num_heads <= 0:
            raise ValueError(f"expected positive num_heads in H_tri, got shape {tuple(tri.shape)}")
        dim = int((math.isqrt(1 + 8 * packed) - 1) // 2)
        if dim <= 0 or dim * (dim + 1) // 2 != packed:
            raise ValueError(f"invalid H_tri packed length {packed} (not triangular D*(D+1)/2)")
        idx = torch.triu_indices(dim, dim, device=tri.device)
        full = torch.zeros((num_heads, dim, dim), dtype=tri.dtype, device=tri.device)
        full[:, idx[0], idx[1]] = tri
        full[:, idx[1], idx[0]] = tri
        return full
    if "H" in tensors:
        full = tensors["H"]
        if full.ndim != 3 or int(full.shape[0]) <= 0 or int(full.shape[1]) <= 0 or int(full.shape[1]) != int(full.shape[2]):
            raise ValueError(f"expected 3D non-empty square H [H, D, D], got shape {tuple(full.shape)}")
        return full
    raise ValueError(f"Hessian file missing canonical 'H_tri' or legacy 'H' (got keys: {sorted(tensors)})")


def _damp_hessian_f64(h_mat: Any, delta: float, min_diag_floor: float, torch: Any) -> Any:
    """Bounded Hessian shrinkage matching quant_plan.cpp::damp_and_cholesky_f64()."""
    h64 = h_mat.to(torch.float64)
    if not bool(torch.isfinite(h64).all()):
        raise ValueError("non-finite entry in calibration Hessian")
    diag = torch.diagonal(h64)
    mean_diag = float(torch.clamp_min(diag, 0.0).mean().item())
    damp = max(delta * mean_diag, min_diag_floor)
    h64 = h64 + torch.eye(h64.shape[0], dtype=torch.float64, device=h64.device) * damp
    # Verify positive-definiteness via Cholesky before passing to EXL3 quantizer.
    torch.linalg.cholesky(h64)
    return h64


def _unpack_exl3_result(res: Any) -> dict[str, Any]:
    """Unpack turboderp-org/exllamav3 quantize_exl3 return value into {trellis, suh, svh} dict."""
    if isinstance(res, dict):
        out = res
    elif isinstance(res, tuple) and res:
        dict_items = [item for item in res if isinstance(item, dict)]
        if not dict_items:
            raise TypeError(f"unexpected quantize_exl3 tuple return without tensor dict: {type(res)}")
        out = dict_items[0]
    else:
        raise TypeError(f"unexpected quantize_exl3 return type: {type(res)}")
    for req in ("trellis", "suh", "svh"):
        if req not in out:
            raise KeyError(f"quantize_exl3 output missing required tensor '{req}'")
    return out


EXL3_MCG_MULT_I32 = int.from_bytes((0xCBAC1FED).to_bytes(4, "little", signed=False), "little", signed=True)


def _quantize_exl3_moe_gpu(
    weight: Any,
    bits: int,
    head_hessians: Any | None,
    device: Any,
    torch: Any,
    *,
    quantize_fn: Any | None = None,
    num_heads: int = MOE_HEADS,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Encode 3D MoE tensor [H*E, N, K] into tela-exact EXL3 (.trellis I16 + .suh/.svh F16)."""
    if bits not in (2, 3, 4):
        raise ValueError(f"EXL3 bitrate K={bits} unsupported (expected K in {{2, 3, 4}})")

    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if (device.type == "cuda" and device.index is None)
        else device
    )
    quantize_batch_fn = None
    if quantize_fn is None:
        if dev.type == "cuda":
            maj, mn = torch.cuda.get_device_capability(dev)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{mn}"
        try:
            from exllamav3.modules.quant.exl3_lib.quantize import (  # type: ignore[import-not-found]
                quantize_exl3 as quantize_fn,
                quantize_exl3_batch as quantize_batch_fn,
            )
        except ImportError as exc:
            raise RuntimeError("exllamav3 is required on GPU worker for EXL3 trellis quantization") from exc

    experts, rows, cols = (int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2]))
    if rows % 128 != 0 or cols % 128 != 0:
        raise ValueError(f"EXL3 requires N,K % 128 == 0, got {(experts, rows, cols)}")
    if num_heads <= 0 or experts % num_heads != 0:
        raise ValueError(f"EXL3 experts={experts} not divisible by num_heads={num_heads}")

    trellis_out = torch.empty((experts, cols // 16, rows // 16, bits * 16), dtype=torch.int16, device="cpu")
    suh_out = torch.empty((experts, cols), dtype=torch.float16, device="cpu")
    svh_out = torch.empty((experts, rows), dtype=torch.float16, device="cpu")
    experts_per_head = experts // num_heads

    if head_hessians is not None and tuple(int(s) for s in head_hessians.shape) != (num_heads, cols, cols):
        raise ValueError(
            f"head_hessians shape {tuple(head_hessians.shape)} != expected {(num_heads, cols, cols)}"
        )

    def _make_qa(seed_val: int) -> dict[str, Any]:
        # MCG codebook (mcg=True, mul1=False, 0xCBAC1FED) required by tela/seppia EXL3 kernels.
        # apply_out_scales=True leverages .svh per-output-channel scales (free at inference).
        return {
            "K": bits,
            "devices": [dev],
            "seed": seed_val,
            "apply_out_scales": True,
            "sigma_reg": 0.025,
            "mcg": True,
            "mul1": False,
        }

    for h_idx in range(num_heads):
        if head_hessians is not None:
            h_eff = _damp_hessian_f64(head_hessians[h_idx].to(device=dev), delta=0.01, min_diag_floor=1e-6, torch=torch)
        else:
            h_eff = torch.eye(cols, dtype=torch.float64, device=dev)
        # H is damped/Cholesky-verified in f64, then cast to f32 for exllamav3 Hadamard ops;
        # count=1 avoids double-dividing diagonal below 1e-20.
        h_data = {"H": h_eff.to(device=dev, dtype=torch.float32), "count": 1, "finalized": False}
        e_start = h_idx * experts_per_head

        if quantize_batch_fn is not None and batch_size > 1:
            for b0 in range(0, experts_per_head, batch_size):
                b1 = min(b0 + batch_size, experts_per_head)
                # CPU BF16/F16 [K, N] -> _WeightStager async-uploads & casts to FP32 on GPU.
                w_batch = [weight[e_start + local_e].transpose(0, 1).contiguous() for local_e in range(b0, b1)]
                h_batch = [h_data] * len(w_batch)  # shared_H=True -> single concatenated ldlq() pass
                qa_batch = [_make_qa(e_start + local_e) for local_e in range(b0, b1)]
                batch_res = quantize_batch_fn(w_batch, h_batch, qa_batch)
                for offset, raw_res in enumerate(batch_res):
                    e_idx = e_start + b0 + offset
                    q_res = _unpack_exl3_result(raw_res)
                    trellis_out[e_idx].copy_(q_res["trellis"].to(torch.int16).cpu())
                    suh_out[e_idx].copy_(q_res["suh"].to(torch.float16).cpu())
                    svh_out[e_idx].copy_(q_res["svh"].to(torch.float16).cpu())
        else:
            for local_e in range(experts_per_head):
                e_idx = e_start + local_e
                w_kn = weight[e_idx].to(device=dev, dtype=torch.float32).transpose(0, 1).contiguous()
                raw_res = quantize_fn(w_kn, h_data, _make_qa(e_idx), return_weight_q=False)
                q_res = _unpack_exl3_result(raw_res)
                trellis_out[e_idx].copy_(q_res["trellis"].to(torch.int16).cpu())
                suh_out[e_idx].copy_(q_res["suh"].to(torch.float16).cpu())
                svh_out[e_idx].copy_(q_res["svh"].to(torch.float16).cpu())

    if not bool(torch.isfinite(suh_out).all()) or not bool(torch.isfinite(svh_out).all()):
        raise RuntimeError("non-finite values detected in EXL3 .suh/.svh scales")
    return {
        "trellis": trellis_out,
        "suh": suh_out,
        "svh": svh_out,
        "mcg": torch.tensor(EXL3_MCG_MULT_I32, dtype=torch.int32),
    }


def _read_safetensors_tensor_names(path: Path) -> list[str]:
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return [k for k in hdr if k != "__metadata__"]


def _default_hf_fetch(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    got = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))
    return Path(got)


def _unlink_shard_file(shard_path: Path) -> None:
    """Delete a staged BF16 source shard (and symlink target if HF cache linked it) to cap peak disk < 60 GB."""
    if shard_path.is_symlink():
        target = shard_path.resolve()
        shard_path.unlink(missing_ok=True)
        if target.is_file():
            target.unlink(missing_ok=True)
    else:
        shard_path.unlink(missing_ok=True)


def stream_quantize_checkpoint(
    src_dir: Path | None,
    out_dir: Path,
    profile: str,
    *,
    hessian_dir: Path | None = None,
    hf_src_repo: str | None = None,
    delete_src_shard: bool = False,
    fetch_file_fn: Any | None = None,
    on_shard_done: Any | None = None,
    shard_indices: list[int] | None = None,
    write_index: bool = True,
) -> dict[str, Any]:
    """Stream-quantize 482B MAGI-2 shard-by-shard (< 8 GB VRAM; < 60 GB disk with --delete-src-shard)."""
    stage_dir = src_dir if src_dir is not None else (out_dir / ".src_stage")
    if stage_dir.resolve() == out_dir.resolve():
        raise ValueError(f"src_dir and out_dir must differ to prevent in-place clobber: {stage_dir}")
    if src_dir is None and not hf_src_repo:
        raise ValueError("either src_dir or hf_src_repo must be provided")

    import torch  # type: ignore[import-not-found]
    from safetensors.torch import load_file, save_file  # type: ignore[import-not-found]

    prof = parse_quant_profile(profile)
    plan = build_quant_plan(prof)
    fetcher = fetch_file_fn or _default_hf_fetch
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = stage_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        if not hf_src_repo:
            raise FileNotFoundError(f"missing source index: {index_path}")
        fetcher(hf_src_repo, "model.safetensors.index.json", stage_dir)
    src_index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = src_index["weight_map"]

    by_shard: dict[str, list[str]] = {}
    for tname, sname in weight_map.items():
        by_shard.setdefault(sname, []).append(tname)

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    h256 = _build_convrot_h256(torch, device)
    has_exl3_profile = prof.startswith("ud-exl3-")
    shard_meta = {
        "format": "pt",
        "tela_quant_profile": prof,
        "tela_nvfp4_layout": "row_major_low_even",
    }
    if has_exl3_profile:
        shard_meta["tela_exl3_codebook"] = "mcg"

    selected_set = set(shard_indices) if shard_indices is not None else None
    out_weight_map: dict[str, str] = {}
    total_written_bytes = 0
    shards_done = 0
    shards_resumed = 0

    for shard_idx, shard_name in enumerate(sorted(by_shard), start=1):
        if selected_set is not None and shard_idx not in selected_set:
            continue
        final_shard = out_dir / shard_name
        if final_shard.is_file():
            for k in _read_safetensors_tensor_names(final_shard):
                out_weight_map[k] = shard_name
            total_written_bytes += final_shard.stat().st_size
            shards_resumed += 1
            print(f"[quant] [{shard_idx}/{len(by_shard)}] resume {shard_name} ({final_shard.stat().st_size / 1e9:.2f} GB)", flush=True)
            continue

        t_shard0 = time.monotonic()
        src_shard = stage_dir / shard_name
        if not src_shard.is_file():
            if not hf_src_repo:
                raise FileNotFoundError(f"missing source shard: {src_shard}")
            src_shard = Path(fetcher(hf_src_repo, shard_name, stage_dir))

        raw_tensors = load_file(str(src_shard), device="cpu")
        out_tensors: dict[str, Any] = {}
        hess_used = 0

        for tname in sorted(raw_tensors):
            prec = classify_tensor(tname, prof)
            tensor = raw_tensors[tname]
            stem = tname[:-7] if tname.endswith(".weight") else tname

            if prec == "bf16":
                out_tensors[tname] = tensor
            elif prec == "int8_convrot":
                q = _quantize_int8_convrot_gpu(tensor, h256, device, torch)
                out_tensors[f"{stem}.weight"] = q["weight"]
                out_tensors[f"{stem}.weight_scale"] = q["weight_scale"]
                out_tensors[f"{stem}.comfy_quant"] = q["comfy_quant"]
            elif prec == "nvfp4":
                q = _quantize_nvfp4_gpu(tensor, device, torch)
                out_tensors[f"{stem}.weight"] = q["weight"]
                out_tensors[f"{stem}.weight_scale"] = q["weight_scale"]
                out_tensors[f"{stem}.weight_scale_2"] = q["weight_scale_2"]
                out_tensors[f"{stem}.comfy_quant"] = q["comfy_quant"]
            else:
                bits = exl3_bits_of(prec)
                layer_idx = parse_layer_index(tname)
                h_path = (
                    hessian_dir / f"layer_{layer_idx:02d}_{'w13' if tname.endswith('W_gate_up') else 'w2'}.safetensors"
                    if hessian_dir is not None
                    else None
                )
                if hessian_dir is not None and not (h_path and h_path.is_file()):
                    raise FileNotFoundError(f"missing required Hessian file for {tname}: {h_path}")
                head_h = (
                    _unpack_head_hessians(load_file(str(h_path), device=str(device)), torch)
                    if (h_path and h_path.is_file())
                    else None
                )
                if head_h is not None:
                    hess_used += 1
                q = _quantize_exl3_moe_gpu(tensor, bits, head_h, device, torch)
                out_tensors[f"{stem}.trellis"] = q["trellis"]
                out_tensors[f"{stem}.suh"] = q["suh"]
                out_tensors[f"{stem}.svh"] = q["svh"]
                out_tensors[f"{stem}.mcg"] = q["mcg"]
                del head_h

        tmp_shard = out_dir / f"{shard_name}.tmp.{os.getpid()}"
        try:
            save_file(out_tensors, str(tmp_shard), metadata=shard_meta)
            with tmp_shard.open("rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp_shard, final_shard)
        except Exception:
            tmp_shard.unlink(missing_ok=True)
            raise

        total_written_bytes += final_shard.stat().st_size
        for k in out_tensors:
            out_weight_map[k] = shard_name
        shards_done += 1
        print(
            f"[quant] [{shard_idx}/{len(by_shard)}] wrote {shard_name} "
            f"({final_shard.stat().st_size / 1e9:.2f} GB, hess={hess_used}) in {time.monotonic() - t_shard0:.1f}s",
            flush=True,
        )
        del raw_tensors, out_tensors
        if delete_src_shard:
            _unlink_shard_file(src_shard)
        if on_shard_done is not None:
            on_shard_done(shard_name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if write_index:
        # Copy required sidecars atomically before committing index LAST.
        for sidecar in ("config.json", "audio_latent_stats.safetensors"):
            src_sidecar = stage_dir / sidecar
            if not src_sidecar.is_file() and hf_src_repo:
                try:
                    src_sidecar = Path(fetcher(hf_src_repo, sidecar, stage_dir))
                except Exception:  # noqa: BLE001
                    src_sidecar = stage_dir / sidecar
            if src_sidecar.is_file():
                atomic_write_bytes(out_dir / sidecar, src_sidecar.read_bytes())

        index_meta: dict[str, Any] = {
            "total_size": total_written_bytes,
            "tela_quant_profile": prof,
            "tela_nvfp4_layout": "row_major_low_even",
            "avg_moe_bpw": plan["avg_moe_bpw"],
            "calibration_suite_repo": CALIBRATION_SUITE_REPO,
            "calibration_suite_family": CALIBRATION_SUITE_FAMILY,
            "calibration_suite_rev": CALIBRATION_SUITE_REV,
        }
        if has_exl3_profile or any(k.endswith(".trellis") for k in out_weight_map):
            index_meta["tela_exl3_codebook"] = "mcg"
        atomic_write_json(
            out_dir / "model.safetensors.index.json",
            {
                "metadata": index_meta,
                "weight_map": out_weight_map,
            },
        )
    if src_dir is None and delete_src_shard:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return {
        "profile": prof,
        "shards_written": shards_done,
        "shards_resumed": shards_resumed,
        "total_bytes": total_written_bytes,
        "total_gb": round(total_written_bytes / 1e9, 2),
        "out_dir": str(out_dir),
    }


def finalize_checkpoint_index(
    out_dir: Path,
    profile: str,
    *,
    hf_src_repo: str = DEFAULT_HF_SRC_REPO,
    stage_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify all 41 quantized shards exist, copy sidecars, and write model.safetensors.index.json."""
    prof = parse_quant_profile(profile)
    plan = build_quant_plan(prof)
    tmp_stage = stage_dir or (Path("/tmp") / f"finalize_{prof}")
    tmp_stage.mkdir(parents=True, exist_ok=True)

    out_weight_map: dict[str, str] = {}
    total_written_bytes = 0
    missing: list[str] = []
    for idx in range(1, SHARD_COUNT + 1):
        sname = f"model-{idx:05d}-of-{SHARD_COUNT:05d}.safetensors"
        p = out_dir / sname
        if not p.is_file():
            missing.append(sname)
            continue
        total_written_bytes += p.stat().st_size
        for k in _read_safetensors_tensor_names(p):
            out_weight_map[k] = sname
    if missing:
        raise FileNotFoundError(f"Cannot finalize {out_dir}: missing {len(missing)} shards: {missing[:5]}")

    for sidecar in ("config.json", "audio_latent_stats.safetensors"):
        dst = out_dir / sidecar
        if not dst.is_file():
            src = _default_hf_fetch(hf_src_repo, sidecar, tmp_stage)
            atomic_write_bytes(dst, src.read_bytes())

    index_meta: dict[str, Any] = {
        "total_size": total_written_bytes,
        "tela_quant_profile": prof,
        "tela_nvfp4_layout": "row_major_low_even",
        "avg_moe_bpw": plan["avg_moe_bpw"],
        "calibration_suite_repo": CALIBRATION_SUITE_REPO,
        "calibration_suite_family": CALIBRATION_SUITE_FAMILY,
        "calibration_suite_rev": CALIBRATION_SUITE_REV,
    }
    if prof.startswith("ud-exl3-") or any(k.endswith(".trellis") for k in out_weight_map):
        index_meta["tela_exl3_codebook"] = "mcg"
    atomic_write_json(
        out_dir / "model.safetensors.index.json",
        {
            "metadata": index_meta,
            "weight_map": out_weight_map,
        },
    )
    return {
        "profile": prof,
        "shard_count": SHARD_COUNT,
        "weight_map_entries": len(out_weight_map),
        "total_bytes": total_written_bytes,
        "total_gb": round(total_written_bytes / 1e9, 2),
        "out_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Optional Modal App Wiring (defaults to cheap L40S, configurable via --gpu / TELA_MODAL_GPU)
# ---------------------------------------------------------------------------

DEFAULT_MODAL_GPU = os.environ.get("TELA_MODAL_GPU", "L40S")

if modal is not None:
    app = modal.App("tela-magi2-quantize")
    vol = modal.Volume.from_name("tela-magi2-quant-scratch", create_if_missing=True)
    # CUDA devel image with nvcc so exllamav3 CUDA extensions compile across sm_89 (L40S/4090), sm_90, sm_120.
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
        .env({"TORCH_CUDA_ARCH_LIST": "8.9;9.0;12.0"})
        .pip_install("torch>=2.6.0", "safetensors>=0.4.5", "huggingface_hub>=0.27.0", "exllamav3")
    )

    @app.function(
        image=image,
        gpu=DEFAULT_MODAL_GPU,
        cpu=12,
        memory=65536,
        timeout=60 * 60 * 12,
        volumes={"/scratch": vol},
        secrets=[modal.Secret.from_name(DEFAULT_MODAL_HF_SECRET)],
    )
    def run_modal_quantize(
        src_repo: str,
        profile: str,
        out_repo: str | None = None,
        hessian_subdir: str = "hessians",
        parity_metrics: dict[str, Any] | None = None,
        skip_parity_gate: bool = False,
        delete_src_shard: bool = True,
        shard_indices: list[int] | None = None,
        write_index: bool = True,
    ) -> dict[str, Any]:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        vol.reload()
        prof = parse_quant_profile(profile)
        # Stage BF16 shards on local container NVMe (/tmp/bf16_stage) so parallel workers never collide.
        src_dir = Path(f"/tmp/bf16_stage_{os.getpid()}")
        out_dir = Path(f"/scratch/out/{prof}")
        hess_dir = Path("/scratch") / hessian_subdir

        try:
            summary = stream_quantize_checkpoint(
                src_dir,
                out_dir,
                prof,
                hessian_dir=hess_dir if hess_dir.is_dir() else None,
                hf_src_repo=src_repo,
                delete_src_shard=delete_src_shard,
                on_shard_done=lambda _name: vol.commit(),
                shard_indices=shard_indices,
                write_index=write_index,
            )
            vol.commit()
        finally:
            shutil.rmtree(src_dir, ignore_errors=True)

        if out_repo and write_index:
            if not skip_parity_gate:
                if not isinstance(parity_metrics, dict):
                    raise RuntimeError(
                        "refusing HF upload without §5.D held-out parity metrics "
                        "(pass --parity-metrics-json or --skip-parity-gate)"
                    )
                gate_res = verify_parity_gate(prof, parity_metrics)
                if not gate_res["passed"]:
                    raise RuntimeError(f"§5.D parity gate FAILED for {prof}: {gate_res['failures']}")
                summary["parity_gate_result"] = gate_res
            api = HfApi()
            api.create_repo(repo_id=out_repo, exist_ok=True, repo_type="model")
            api.upload_folder(folder_path=str(out_dir), repo_id=out_repo, repo_type="model")
            summary["uploaded_repo"] = out_repo
            shutil.rmtree(out_dir, ignore_errors=True)
            vol.commit()
        return summary

    @app.function(
        image=image,
        cpu=4,
        memory=8192,
        timeout=600,
        volumes={"/scratch": vol},
        secrets=[modal.Secret.from_name(DEFAULT_MODAL_HF_SECRET)],
    )
    def run_modal_finalize(src_repo: str, profile: str) -> dict[str, Any]:
        vol.reload()
        prof = parse_quant_profile(profile)
        out_dir = Path(f"/scratch/out/{prof}")
        res = finalize_checkpoint_index(out_dir, prof, hf_src_repo=src_repo)
        vol.commit()
        return res

    @app.local_entrypoint()
    def modal_main(
        profile: str = "ud-exl3-2.5",
        src_repo: str = DEFAULT_HF_SRC_REPO,
        out_repo: str = "",
        gpu: str = DEFAULT_MODAL_GPU,
        dry_run: bool = False,
        json_out: str = "",
        parity_metrics_json: str = "",
        skip_parity_gate: bool = False,
        delete_src_shard: bool = True,
        only_shards: str = "",
        workers: int = 1,
        finalize_only: bool = False,
    ) -> None:
        prof = parse_quant_profile(profile)
        if dry_run:
            plan = build_quant_plan(prof)
            print(format_dry_run_plan(plan))
            if json_out:
                atomic_write_json(Path(json_out), plan)
            return
        if finalize_only:
            res = run_modal_finalize.remote(src_repo, prof)
            print(json.dumps(res, indent=2))
            return
        # Fail fast locally before provisioning a Modal GPU worker.
        parity_metrics = load_and_validate_parity_metrics(
            prof,
            parity_metrics_json or None,
            out_repo=out_repo or None,
            skip_parity_gate=skip_parity_gate,
        )
        fn = run_modal_quantize.with_options(gpu=gpu) if gpu != DEFAULT_MODAL_GPU else run_modal_quantize

        if only_shards.strip():
            shard_list: list[int] = []
            for tok in only_shards.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "-" in tok:
                    a, b = tok.split("-", 1)
                    shard_list.extend(range(int(a), int(b) + 1))
                else:
                    shard_list.append(int(tok))
            shard_list = sorted(set(shard_list))
            if workers > 1 and len(shard_list) > 1:
                chunks = [shard_list[i::workers] for i in range(min(workers, len(shard_list)))]
                args = [
                    (src_repo, prof, None, "hessians", None, True, delete_src_shard, ch, False)
                    for ch in chunks
                ]
                results = list(fn.starmap(args))
                print(json.dumps({"workers": len(chunks), "results": results}, indent=2))
            else:
                res = fn.remote(
                    src_repo=src_repo,
                    profile=prof,
                    out_repo=None,
                    delete_src_shard=delete_src_shard,
                    shard_indices=shard_list,
                    write_index=False,
                )
                print(json.dumps(res, indent=2))
            return

        if workers > 1:
            if out_repo:
                raise ValueError("--out-repo is not supported with --workers > 1; upload after finalize")
            all_shards = list(range(1, SHARD_COUNT + 1))
            chunks = [all_shards[i::workers] for i in range(workers)]
            args = [
                (src_repo, prof, None, "hessians", None, True, delete_src_shard, ch, False)
                for ch in chunks
            ]
            worker_res = list(fn.starmap(args))
            fin = run_modal_finalize.remote(src_repo, prof)
            print(json.dumps({"workers": workers, "worker_results": worker_res, "final": fin}, indent=2))
            return

        res = fn.remote(
            src_repo=src_repo,
            profile=prof,
            out_repo=out_repo or None,
            parity_metrics=parity_metrics,
            skip_parity_gate=skip_parity_gate,
            delete_src_shard=delete_src_shard,
        )
        print(json.dumps(res, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MAGI-2 (482B) mixed-precision EXL3 / Dynamic-NVFP4 planner, local 24 GB GPU streamer, verifier & optional Modal quantizer."
    )
    p.add_argument("--profile", required=True, help=f"Quant profile ({', '.join(PROFILES)})")
    p.add_argument("--dry-run", action="store_true", help="Print offline 40-layer plan & schema audit (zero GPU/Modal)")
    p.add_argument("--local", action="store_true", help="Run first-class local shard-by-shard streaming quant (< 8 GB peak VRAM)")
    p.add_argument("--src-dir", type=Path, default=None, help="Local BF16 checkpoint dir (or shard staging dir with --hf-src-repo)")
    p.add_argument("--hf-src-repo", default=None, help=f"HF repo ID to stream BF16 shards one at a time (e.g. {DEFAULT_HF_SRC_REPO})")
    p.add_argument("--delete-src-shard", action="store_true", help="Delete each BF16 source shard immediately after committing quantized shard (< 60 GB peak disk)")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for quantized checkpoint shards")
    p.add_argument("--hessian-dir", type=Path, default=None, help="Optional pre-captured multi-timestep Hessian dir")
    p.add_argument("--gpu", default=DEFAULT_MODAL_GPU, help=f"Modal GPU type when run via modal (default: {DEFAULT_MODAL_GPU})")
    p.add_argument("--verify-parity-json", type=Path, default=None, help="Verify held-out §5.D parity metrics JSON")
    p.add_argument("--json-out", type=Path, default=None, help="Write plan, summary, or parity gate JSON report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_parity_json is not None:
        try:
            metrics = json.loads(args.verify_parity_json.read_text(encoding="utf-8"))
            res = verify_parity_gate(args.profile, metrics)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"magi2_quantize_modal: error: {exc}", file=sys.stderr)
            return 2
        if args.json_out is not None:
            atomic_write_json(args.json_out, res)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    try:
        prof = parse_quant_profile(args.profile)
        plan = build_quant_plan(prof)
    except ValueError as exc:
        print(f"magi2_quantize_modal: error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run or (not args.local and args.src_dir is None and args.hf_src_repo is None and args.out_dir is None):
        print(format_dry_run_plan(plan))
        if args.json_out is not None:
            atomic_write_json(args.json_out, plan)
        return 0

    if args.out_dir is None or (args.src_dir is None and not args.hf_src_repo):
        print(
            "magi2_quantize_modal: error: --out-dir and either --src-dir or --hf-src-repo are required for local streaming quant",
            file=sys.stderr,
        )
        return 2

    summary = stream_quantize_checkpoint(
        args.src_dir,
        args.out_dir,
        prof,
        hessian_dir=args.hessian_dir,
        hf_src_repo=args.hf_src_repo,
        delete_src_shard=args.delete_src_shard,
    )
    if args.json_out is not None:
        atomic_write_json(args.json_out, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
