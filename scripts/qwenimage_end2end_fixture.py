"""Render one Qwen-Image 2.1 reference edit with the diffusers pipeline, from tela's own noise.

Both engines then start from the same initial latent, so the two output images are comparable
directly rather than only in distribution.

  python3 scripts/qwenimage_end2end_fixture.py \
      --model <diffusers dir> --ref <image> --prompt @<file> \
      --steps 50 --cfg 4.0 --seed 101 --out /tmp/reference.png

Compare the result against tela's own render with scripts/compare_images.py.
"""

import argparse
import pathlib
import sys

import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tela_noise  # noqa: E402

LATENT_CHANNELS = 64
# `vae_scale_factor * 2`: the autoencoder's stride times the transformer's 2x2 latent grouping.
MULTIPLE = 32


def fit(output_side: int, width: int, height: int) -> tuple[int, int]:
    """models::qwenimage::prompt_format::fit -- hold the ratio, match the area, snap to 32."""
    import math

    ratio = width / height
    w = math.sqrt(output_side * output_side * ratio)

    def snap(value: float) -> int:
        # C++ rounds half to even here (std::nearbyint under the default mode), as does Python.
        return max(MULTIPLE, int(round(value / MULTIPLE)) * MULTIPLE)

    return snap(w), snap(w / ratio)


def read_prompt(value: str) -> str:
    if value.startswith("@"):
        return pathlib.Path(value[1:]).read_text(encoding="utf-8").strip()
    return value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--ref", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--prompt-neg", default=" ")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--side", type=int, default=1024, help="output area, as its square side")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--offload", action="store_true", help="stage the stages through host RAM")
    args = ap.parse_args()

    prompt = read_prompt(args.prompt)
    images = [Image.open(p).convert("RGB") for p in args.ref]

    # tela's output size: what was asked for, else the last reference fitted to the target area.
    if args.width > 0 and args.height > 0:
        width, height = args.width, args.height
    elif images:
        width, height = fit(args.side, images[-1].width, images[-1].height)
    else:
        width = height = args.side
    width, height = width // MULTIPLE * MULTIPLE, height // MULTIPLE * MULTIPLE

    rows = (height // 16) * (width // 16)
    noise = torch.from_numpy(tela_noise.normal(rows * LATENT_CHANNELS, args.seed, 0))
    noise = noise.reshape(1, rows, LATENT_CHANNELS)
    print(f"output {width}x{height}, {rows} latent rows, noise[0,0,:3]={noise[0, 0, :3].tolist()}")

    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if args.offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")

    result = pipe(
        image=images or None,
        prompt=prompt,
        negative_prompt=args.prompt_neg,
        true_cfg_scale=args.cfg,
        num_inference_steps=args.steps,
        height=height,
        width=width,
        latents=noise,
        output_type="pil",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
