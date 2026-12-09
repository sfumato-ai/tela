"""Dump FlowMatchEulerDiscreteScheduler sigmas for tests/cpu/qwenimage_schedule.cpp.

CPU only -- the scheduler is pure arithmetic, so this needs no GPU.

  python3 scripts/qwenimage_schedule_fixture.py --model <diffusers dir> --out <fixture.safetensors>
"""

import argparse
import pathlib

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift
from safetensors.torch import save_file

# (steps, target latent tokens): the reference default, a short schedule, the fewest steps that have
# a schedule at all, and both ends of the shift ramp. One step is left out on purpose: the reference
# divides by zero there and returns NaN.
CASES = [(50, 4624), (20, 1156), (8, 256), (4, 10000), (2, 4624)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    config = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model / "scheduler").config
    tensors = {}
    meta = []
    for steps, tokens in CASES:
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
        mu = calculate_shift(
            tokens,
            config.get("base_image_seq_len", 256),
            config.get("max_image_seq_len", 4096),
            config.get("base_shift", 0.5),
            config.get("max_shift", 1.15),
        )
        sigmas = np.linspace(1.0, 1 / steps, steps)
        scheduler.set_timesteps(sigmas=sigmas, mu=mu, device="cpu")
        tensors[f"sigmas.{steps}.{tokens}"] = scheduler.sigmas.detach().cpu().float().contiguous()
        meta.append([steps, tokens])
        print(f"steps={steps:3d} tokens={tokens:6d} mu={mu:.6f} sigmas[0]={scheduler.sigmas[0]:.6f} "
              f"sigmas[-2]={scheduler.sigmas[-2]:.6f} sigmas[-1]={scheduler.sigmas[-1]:.6f}")

    tensors["cases"] = torch.tensor(meta, dtype=torch.int32).contiguous()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
