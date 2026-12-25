"""Dump a miniature Qwen-Image 2.1 forward as a parity fixture for the tela C++ port.

Weights are stored in bf16 (what tela loads); the reference runs in fp32 so the stored
activations are a high-precision oracle, and the C++ side's bf16 error is measured against them.
Per-block outputs are captured so a mismatch localises to one layer instead of the whole stack.
"""

import argparse
import json
import math
import pathlib

import torch
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from safetensors.torch import save_file

CFG = dict(
    patch_size=1,
    in_channels=64,
    out_channels=64,
    # Four, not two: a block that reads the wrong block's cached keys still looks almost right with
    # two of them, and that bug shipped once already.
    num_layers=4,
    attention_head_dim=128,
    num_attention_heads=2,
    context_in_dim=256,
    mlp_ratio=3,
    axes_dims_rope=(16, 56, 56),
    eps=1e-6,
    causal_condition=True,
)

# One 8x8 condition image then one 8x8 target, each 64 latent tokens = 16 vision-language slots.
COND = (1, 8, 8)
TARGET = (1, 8, 8)
TEXT_HEAD, TEXT_TAIL = 10, 10


def build_inputs(device):
    cond_tokens = math.prod(COND)
    target_tokens = math.prod(TARGET)
    cond_slots, target_slots = cond_tokens // 4, target_tokens // 4

    # img_mask spans the vision-language sequence plus the zero slots appended for the target.
    img_mask = torch.zeros(TEXT_HEAD + cond_slots + TEXT_TAIL + target_slots, dtype=torch.bool)
    img_mask[TEXT_HEAD : TEXT_HEAD + cond_slots] = True
    img_mask[TEXT_HEAD + cond_slots + TEXT_TAIL :] = True
    img_mask = img_mask[None].to(device)

    txt_len = TEXT_HEAD + cond_slots + TEXT_TAIL
    gen = torch.Generator(device="cpu").manual_seed(7)
    hidden = torch.randn(1, cond_tokens + target_tokens, CFG["in_channels"], generator=gen)
    encoder = torch.randn(1, txt_len, CFG["context_in_dim"], generator=gen)
    assert int(img_mask.sum()) * 4 == cond_tokens + target_tokens

    return (
        hidden.to(device),
        encoder.to(device),
        torch.tensor([0.7], dtype=torch.float32, device=device),
        [[COND, TARGET]],
        img_mask,
    )


def to_flat(state):
    """Invert diffusers' `convert_qwen_image21_transformer_checkpoint_to_diffusers`.

    tela reads the flat ComfyUI names, where SwiGLU's gate and up projections are one GEMM with the
    gate rows first. Everything else is already named identically.
    """
    flat, halves = {}, {}
    for key, value in state.items():
        for leaf, slot in (("img_mlp.gate_layer.weight", "gate"), ("img_mlp.proj.weight", "up")):
            if key.endswith(leaf):
                fused = key[: -len(leaf)] + "img_mlp.gate_up.weight"
                halves.setdefault(fused, {})[slot] = value
                break
        else:
            flat[key] = value

    for fused, parts in halves.items():
        assert set(parts) == {"gate", "up"}, f"{fused} is missing a half: {sorted(parts)}"
        flat[fused] = torch.cat([parts["gate"], parts["up"]], dim=0)
    return flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1234)
    model = QwenImage21Transformer2DModel(**CFG).to(device=device, dtype=torch.float32).eval()

    # Round every weight through bf16 so the C++ side starts from bit-identical values.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))

    hidden, encoder, timestep, img_shapes, img_mask = build_inputs(device)

    captured = {}

    def keep(name):
        def hook(_module, _inputs, out):
            captured[name] = out.detach() if torch.is_tensor(out) else out
        return hook

    for index, block in enumerate(model.transformer_blocks):
        block.register_forward_hook(keep(f"block_out.{index}"))

    # Stage boundaries, so a C++ mismatch localises instead of pointing at the whole stack.
    model.time_text_embed.register_forward_hook(keep("stage.temb"))
    model.modulation.register_forward_hook(keep("stage.modulation"))
    model.pos_embed.register_forward_hook(keep("stage.rotary_emb"))
    model.img_in.register_forward_hook(keep("stage.img_in"))
    model.txt_in.register_forward_hook(keep("stage.txt_in"))
    model.transformer_blocks[0].register_forward_pre_hook(
        lambda _m, args, kwargs: captured.__setitem__("stage.joint_in", kwargs["hidden_states"].detach()),
        with_kwargs=True,
    )

    with torch.no_grad():
        out = model(
            hidden_states=hidden,
            encoder_hidden_states=encoder,
            timestep=timestep,
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]

    tensors = {k: v.detach().to(torch.bfloat16).cpu() for k, v in to_flat(model.state_dict()).items()}
    tensors["input.hidden_states"] = hidden.cpu()
    tensors["input.encoder_hidden_states"] = encoder.cpu()
    tensors["input.timestep"] = timestep.cpu()
    tensors["input.img_mask"] = img_mask.to(torch.uint8).cpu()
    tensors["output.sample"] = out.float().cpu()
    for name, value in captured.items():
        if not torch.is_tensor(value):
            continue
        # The rotary table is complex; store it as interleaved (real, imag) pairs.
        tensors[name] = (torch.view_as_real(value) if torch.is_complex(value) else value).float().cpu()

    ids, target_mask = model.build_token_metadata(
        torch.repeat_interleave(img_mask[0], torch.where(img_mask, 4, 1)[0]), img_shapes[0]
    )
    tensors["stage.image_ids"] = ids.to(torch.int32).cpu()
    tensors["stage.target_token_mask"] = target_mask.to(torch.uint8).cpu()

    meta = {
        "config": json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in CFG.items()}),
        "img_shapes": json.dumps([[list(s) for s in img_shapes[0]]]),
        "text_head": str(TEXT_HEAD),
        "text_tail": str(TEXT_TAIL),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out), metadata=meta)

    print(f"wrote {args.out}")
    print(f"  tensors        = {len(tensors)}")
    print(f"  joint seq len  = {captured['block_out.0'].shape[1]}")
    print(f"  output.sample  = {tuple(out.shape)}  absmax={out.abs().max():.6f}")
    for name in sorted(tensors):
        if name.startswith(("stage.", "block_out.")):
            t = tensors[name]
            print(f"  {name:<24} {tuple(t.shape)}  absmax={t.abs().max():.6f}")


if __name__ == "__main__":
    main()
