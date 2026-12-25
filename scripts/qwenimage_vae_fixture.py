#!/usr/bin/env python3
"""Builds a miniature Qwen-Image 2.1 VAE, runs it, and dumps weights plus per-stage taps.

The weights are renamed to the flat ComfyUI layout tela loads, and every tensor is rounded through
bf16 first so the oracle sees exactly the values the engine will. Run it in a venv with diffusers
0.43+ (the release that carries `AutoencoderKLQwenImage21`).
"""

import argparse
import pathlib

import torch
from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from safetensors.torch import save_file

# Small enough to diff by hand, wide enough to exercise every module the full model has: five
# stages with a channel change (so `shortcut` appears), four spatial resamples, the attention mid
# block, and the residual avg/dup shortcuts.
BASE_DIM = 8
DECODER_BASE_DIM = 16
Z_DIM = 8
DIM_MULT = [1, 2, 4, 8, 8]
RES_BLOCKS = 2
IMAGE_CHANNELS = 4
# 384 / 16 = a 24x24 latent: 576 mid-block pixels, which crosses the engine's 512-query
# attention tile and leaves a ragged last tile rather than an even split.
SIDE = 384


def rename(key: str, res_blocks: int) -> str:
    """diffusers module paths -> the flat ComfyUI names tela reads."""
    resnet_leaf = {
        "norm1.gamma": "residual.0.gamma",
        "conv1.weight": "residual.2.weight",
        "conv1.bias": "residual.2.bias",
        "norm2.gamma": "residual.3.gamma",
        "conv2.weight": "residual.6.weight",
        "conv2.bias": "residual.6.bias",
        "conv_shortcut.weight": "shortcut.weight",
        "conv_shortcut.bias": "shortcut.bias",
    }
    if key.startswith("quant_conv."):
        return key.replace("quant_conv.", "conv1.")
    if key.startswith("post_quant_conv."):
        return key.replace("post_quant_conv.", "conv2.")

    for side, blocks, sampler in (("encoder", "down_blocks", "downsampler"),
                                  ("decoder", "up_blocks", "upsampler")):
        stages = "downsamples" if side == "encoder" else "upsamples"
        if key == f"{side}.conv_in.weight" or key == f"{side}.conv_in.bias":
            return key.replace("conv_in.", "conv1.")
        if key.startswith(f"{side}.norm_out."):
            return f"{side}.head.0.gamma"
        if key.startswith(f"{side}.conv_out."):
            return key.replace("conv_out.", "head.2.")
        if key.startswith(f"{side}.mid_block."):
            tail = key[len(f"{side}.mid_block."):]
            if tail.startswith("resnets."):
                index, leaf = tail[len("resnets."):].split(".", 1)
                return f"{side}.middle.{int(index) * 2}.{resnet_leaf[leaf]}"
            tail = tail[len("attentions.0."):]
            return f"{side}.middle.1.{tail}"
        if key.startswith(f"{side}.{blocks}."):
            tail = key[len(f"{side}.{blocks}."):]
            stage, tail = tail.split(".", 1)
            if tail.startswith("resnets."):
                index, leaf = tail[len("resnets."):].split(".", 1)
                return f"{side}.{stages}.{stage}.{stages}.{index}.{resnet_leaf[leaf]}"
            # The sampler always sits right after this stage's resnets.
            count = res_blocks if side == "encoder" else res_blocks + 1
            return f"{side}.{stages}.{stage}.{stages}.{count}.{tail[len(sampler) + 1:]}"
    raise KeyError(f"no flat name for {key}")


# diffusers builds every convolution here on nn.Conv2d, so its weights are all 4D, while the
# checkpoint stores the causal ones 5D as [K, C, T, R, S] with the single tap folded in. These
# twelve are the exceptions the checkpoint also keeps 2D: the eight spatial resamples and the four
# attention projections. Norm gammas are not weights and keep their own rank either way.
FLAT_2D = (".resample.", ".to_qkv.", ".proj.")


def to_flat(state: dict, res_blocks: int) -> dict:
    """Renames to the flat ComfyUI layout and gives each weight the rank the checkpoint uses."""
    out = {}
    for key, value in state.items():
        flat = rename(key, res_blocks)
        if flat.endswith(".weight"):
            want = 4 if any(mark in flat for mark in FLAT_2D) else 5
            if value.ndim == 4 and want == 5:
                value = value.unsqueeze(2)
            if value.ndim != want:
                raise ValueError(f"{flat} is {value.ndim}D, the checkpoint stores it {want}D")
        out[flat] = value.contiguous()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    torch.manual_seed(7)
    model = AutoencoderKLQwenImage21(
        base_dim=BASE_DIM,
        decoder_base_dim=DECODER_BASE_DIM,
        z_dim=Z_DIM,
        dim_mult=DIM_MULT,
        num_res_blocks=RES_BLOCKS,
        attn_scales=[],
        temperal_downsample=[False, True, True, True],
        dropout=0.0,
        is_residual=True,
        in_channels=IMAGE_CHANNELS,
        out_channels=IMAGE_CHANNELS,
        scale_factor_spatial=16,
    ).eval()

    # Round every parameter through bf16 so the fp32 oracle starts from the engine's own values.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())

    taps: dict[str, torch.Tensor] = {}

    def tap(name):
        def hook(_module, _args, output):
            value = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(value):
                taps[name] = value.detach().float().cpu().contiguous()
        return hook

    handles = [model.encoder.conv_in.register_forward_hook(tap("enc.conv_in"))]
    for i, block in enumerate(model.encoder.down_blocks):
        handles.append(block.register_forward_hook(tap(f"enc.down.{i}")))
    handles.append(model.encoder.mid_block.register_forward_hook(tap("enc.mid")))
    handles.append(model.encoder.register_forward_hook(tap("enc.out")))
    handles.append(model.quant_conv.register_forward_hook(tap("enc.quant")))
    handles.append(model.post_quant_conv.register_forward_hook(tap("dec.post_quant")))
    handles.append(model.decoder.conv_in.register_forward_hook(tap("dec.conv_in")))
    handles.append(model.decoder.mid_block.register_forward_hook(tap("dec.mid")))
    for i, block in enumerate(model.decoder.up_blocks):
        handles.append(block.register_forward_hook(tap(f"dec.up.{i}")))
    handles.append(model.decoder.register_forward_hook(tap("dec.out")))

    # A real u8 photo, converted exactly the way the engine's `pack_image` does, so the oracle and
    # the engine start from identical values and the production entry point is what gets tested.
    rgb = torch.randint(0, 256, (SIDE, SIDE, 3), dtype=torch.uint8)
    image = torch.empty(1, IMAGE_CHANNELS, 1, SIDE, SIDE)
    image[0, :3, 0] = rgb.permute(2, 0, 1).float() * (2.0 / 255.0) - 1.0
    image[:, 3] = 1.0  # the alpha channel a photo pipeline pads to opaque
    with torch.no_grad():
        posterior = model.encode(image).latent_dist
        latent = posterior.mode().clone()
        decoded = model.decode(latent).sample.clone()
    for h in handles:
        h.remove()

    tensors = to_flat({k: v.detach() for k, v in model.state_dict().items()}, RES_BLOCKS)
    tensors = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
    tensors["input.rgb"] = rgb.contiguous()
    tensors["input.image"] = image
    tensors["output.latent"] = latent.float()
    tensors["output.decoded"] = decoded.float()
    for name, value in taps.items():
        tensors[f"stage.{name}"] = value

    mean = torch.tensor(model.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(model.config.latents_std).view(1, -1, 1, 1, 1)
    tensors["output.scaled"] = ((latent.float() - mean[:, :Z_DIM]) / std[:, :Z_DIM]).contiguous()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(f"wrote {args.out} with {len(tensors)} tensors")
    for name in sorted(k for k in tensors if not k.startswith(("enc", "dec", "conv"))):
        print(f"  {name:22s} {tuple(tensors[name].shape)}")


if __name__ == "__main__":
    main()
