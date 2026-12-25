#!/usr/bin/env python3
"""Dumps what Qwen-Image 2.1's processor makes of a prompt and a condition image.

The engine builds the same chat template and vision expansion itself, so this records the reference
token ids, grid and image mask to compare against. Processor only -- no model weights are loaded.
Run it in a venv with diffusers 0.43+ and the matching transformers.
"""

import argparse
import math
import pathlib

import torch
from PIL import Image as PILImage
from safetensors.torch import save_file
from transformers import Qwen3VLProcessor

SYS_PROMPT = "Comprehend and analyze the provided prompt."
TEMPLATE_T2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
)
TEMPLATE_TI2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    f"<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{{}}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)


def calculate_dimensions(target_area: int, ratio: float):
    """The pipeline's own resize: keep the aspect ratio, land on multiples of 32."""
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processor", required=True, type=pathlib.Path)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--ref-width", type=int, default=1024, help="the condition image's own size")
    ap.add_argument("--ref-height", type=int, default=1536)
    ap.add_argument("--output-resolution", type=int, default=1328)
    ap.add_argument("-o", "--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    processor = Qwen3VLProcessor.from_pretrained(str(args.processor))
    img_token_id = processor.tokenizer.encode("<|image_pad|>")[0]

    sys_message = [{"role": "system", "content": [{"type": "text", "text": SYS_PROMPT}]}]
    drop_idx = len(processor.apply_chat_template(sys_message, tokenize=True, return_dict=False)[0])

    # What the pipeline resizes a condition image to before anything sees it.
    input_width, input_height = calculate_dimensions(
        args.output_resolution * args.output_resolution, args.ref_width / args.ref_height
    )
    # A flat image: only its size reaches the ids and the grid, and the engine's own test cannot
    # carry pixels it has no reference decoder for.
    condition = PILImage.new("RGB", (input_width, input_height), (127, 127, 127))

    both = {}
    for name, text, images in (
        ("t2i", TEMPLATE_T2I.format(args.prompt), None),
        ("ti2i", TEMPLATE_TI2I.format(args.prompt), [condition]),
    ):
        kwargs = {"text": [text], "padding": True, "padding_side": "left", "return_tensors": "pt"}
        if images is not None:
            kwargs["images"] = images
        out = processor(**kwargs)
        ids = out.input_ids[0]
        both[f"{name}.ids"] = ids.to(torch.int32)
        kept = ids[out.attention_mask[0].bool()][drop_idx:]
        both[f"{name}.kept_ids"] = kept.to(torch.int32)
        both[f"{name}.img_mask"] = (kept == img_token_id).to(torch.uint8)
        if images is not None:
            both[f"{name}.grid_thw"] = out.image_grid_thw.to(torch.int32)

    both["meta"] = torch.tensor(
        [drop_idx, img_token_id, input_width, input_height, args.ref_width, args.ref_height,
         args.output_resolution],
        dtype=torch.int32,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(both, str(args.out))
    print(f"wrote {args.out}")
    print(f"  drop_idx={drop_idx} img_token_id={img_token_id}")
    print(f"  condition resized to {input_width}x{input_height} "
          f"(from {args.ref_width}x{args.ref_height}, target {args.output_resolution})")
    print(f"  grid_thw={both['ti2i.grid_thw'].tolist()}")
    for key in sorted(both):
        print(f"  {key:18s} {tuple(both[key].shape)}")


if __name__ == "__main__":
    main()
