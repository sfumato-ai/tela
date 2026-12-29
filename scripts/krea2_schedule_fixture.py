"""Dump FlowMatchEulerDiscreteScheduler sigmas for tests/cpu/krea2_schedule.cpp.

CPU only -- the scheduler is pure arithmetic, so this needs no GPU.

The Krea 2 checkpoints ship as single ComfyUI files with no `scheduler/` config, so the scheduler
is built here from the values the reference pipeline itself carries: `calculate_shift`'s own
parameter defaults for the two shift ends, and the fallbacks `Krea2Pipeline` passes to
`scheduler.config.get(...)` for the two sequence lengths. Those are read out of the installed
module rather than retyped, so a drift upstream fails here.

  python3 scripts/krea2_schedule_fixture.py --out <fixture.safetensors>
"""

import argparse
import inspect
import pathlib
import re

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.krea2 import pipeline_krea2
from safetensors.torch import save_file

# (steps, image tokens, distilled): the turbo default, the base default, the fewest steps there
# are, and both ends of the shift ramp. The distilled cases ignore the token count, so one of
# them pairs an absurd resolution with the fixed shift to prove it.
CASES = [(8, 4608, True), (28, 4608, False), (1, 1024, True), (4, 256, False), (4, 65536, False),
         (8, 65536, True)]


def reference_shift():
    """The shift parameters the installed reference uses, not a retyped copy of them."""
    defaults = inspect.signature(pipeline_krea2.calculate_shift).parameters
    source = inspect.getsource(pipeline_krea2.Krea2Pipeline.__call__)
    seq = {}
    for name in ("base_image_seq_len", "max_image_seq_len"):
        match = re.search(rf'"{name}",\s*(\d+)', source)
        if match is None:
            raise SystemExit(f"could not find the pipeline's {name} fallback")
        seq[name] = int(match.group(1))
    return dict(
        base_shift=defaults["base_shift"].default,
        max_shift=defaults["max_shift"].default,
        **seq,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    shift = reference_shift()
    print("reference shift parameters: " + ", ".join(f"{k}={v}" for k, v in sorted(shift.items())))

    tensors = {}
    meta = []
    for steps, tokens, distilled in CASES:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            use_dynamic_shifting=True,
            base_shift=shift["base_shift"],
            max_shift=shift["max_shift"],
            base_image_seq_len=shift["base_image_seq_len"],
            max_image_seq_len=shift["max_image_seq_len"],
        )
        if distilled:
            mu = 1.15
        else:
            mu = pipeline_krea2.calculate_shift(
                tokens,
                shift["base_image_seq_len"],
                shift["max_image_seq_len"],
                shift["base_shift"],
                shift["max_shift"],
            )
        sigmas = np.linspace(1.0, 1 / steps, steps)
        scheduler.set_timesteps(sigmas=sigmas, mu=mu, device="cpu")
        key = f"sigmas.{steps}.{tokens}.{int(distilled)}"
        tensors[key] = scheduler.sigmas.detach().cpu().float().contiguous()
        meta.append([steps, tokens, int(distilled)])
        print(f"steps={steps:3d} tokens={tokens:6d} distilled={int(distilled)} mu={mu:.6f} "
              f"sigmas[0]={scheduler.sigmas[0]:.6f} sigmas[-2]={scheduler.sigmas[-2]:.6f} "
              f"sigmas[-1]={scheduler.sigmas[-1]:.6f}")

    tensors["cases"] = torch.tensor(meta, dtype=torch.int32).contiguous()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
