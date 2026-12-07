#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

PEFT_INFIX_RE = re.compile(r"\.(lora_A|lora_B|lora_down|lora_up)\.[^.]+\.weight$")
REQUIRED_BASIS_KEYS = (
    "proj_out.basis_proj.lora_A.weight",
    "proj_out.basis_proj.lora_B.weight",
)


def extract_state_dict(obj: object) -> dict[str, torch.Tensor]:
    if not isinstance(obj, dict):
        raise ValueError("checkpoint root is not a dictionary")
    for key in ("ema", "state_dict"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            return sub
    return obj


def normalize_key(key: str) -> str:
    if key.startswith("base_model.model."):
        key = key[len("base_model.model."):]
    return PEFT_INFIX_RE.sub(r".\1.weight", key)


def validate_pairings(tensors: dict[str, torch.Tensor]) -> None:
    for req in REQUIRED_BASIS_KEYS:
        if req not in tensors:
            raise ValueError(f"missing required basis tensor '{req}'")
    pairs = ((".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight"))
    for k in tensors:
        for down, up in pairs:
            if k.endswith(down):
                peer = k[: -len(down)] + up
                if peer not in tensors:
                    raise ValueError(f"unpaired tensor '{k}' is missing '{peer}'")
            elif k.endswith(up):
                peer = k[: -len(up)] + down
                if peer not in tensors:
                    raise ValueError(f"unpaired tensor '{k}' is missing '{peer}'")


def infer_final_step_scale(src: Path) -> float:
    return 0.6 if "ref2va" in src.name.lower() else 0.5


def convert(src: Path, dst: Path, final_step_scale: float | None, steps: int, lora_alpha: float | None) -> None:
    if steps < 1:
        raise ValueError(f"--steps must be >= 1, got {steps}")
    scale = infer_final_step_scale(src) if final_step_scale is None else final_step_scale
    if not (scale > 0.0):
        raise ValueError(f"--final-step-scale must be > 0, got {scale}")

    raw = extract_state_dict(torch.load(str(src), map_location="cpu", weights_only=True))
    out: dict[str, torch.Tensor] = {}
    origins: dict[str, str] = {}
    for orig_key, val in raw.items():
        if not isinstance(val, torch.Tensor):
            continue
        norm_key = normalize_key(orig_key)
        if norm_key in out:
            raise ValueError(f"duplicate normalized key '{norm_key}' from '{origins[norm_key]}' and '{orig_key}'")
        origins[norm_key] = orig_key
        t = val.detach().cpu()
        if norm_key.endswith(".alpha"):
            out[norm_key] = t.to(torch.float32).contiguous()
        else:
            out[norm_key] = t.to(torch.bfloat16).contiguous()

    validate_pairings(out)
    meta = {
        "horizon_basis": "triangular",
        "horizon_final_step_scale": f"{scale:g}",
        "horizon_steps": str(steps),
    }
    if lora_alpha is not None:
        meta["lora_alpha"] = f"{lora_alpha:g}"

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.name}.tmp.{os.getpid()}"
    try:
        save_file(out, str(tmp), metadata=meta)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert NVIDIA AnyFlow 2.0 .pt checkpoint to tela .safetensors")
    ap.add_argument("src", type=Path, help="Input AnyFlow 2.0 .pt checkpoint")
    ap.add_argument("dst", type=Path, help="Output .safetensors path")
    ap.add_argument("--final-step-scale", type=float, default=None, help="Final step scale (default: 0.6 Ref2VA, 0.5 T2VA)")
    ap.add_argument("--steps", type=int, default=4, help="Default step count written to horizon_steps metadata (default: 4)")
    ap.add_argument("--lora-alpha", type=float, default=None, help="Optional lora_alpha metadata override")
    args = ap.parse_args(argv)
    convert(args.src, args.dst, args.final_step_scale, args.steps, args.lora_alpha)
    print(f"converted {args.src} -> {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
