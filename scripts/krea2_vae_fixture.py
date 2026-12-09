"""Dump a Wan 2.1 autoencoder encode and decode for tests/l0/krea2_vae.cpp.

Krea 2 decodes with the original Qwen-Image autoencoder, which is Wan 2.1's. The checkpoint ships
as a single ComfyUI file; `convert_wan_vae_to_diffusers` turns it into the reference module's own
names, and this script asserts that mapping is complete -- no missing and no unexpected keys -- so
a drift upstream fails here rather than as a soft image.

Both directions run the way the pipeline runs them: one frame, which is the only case tela
implements. Per-stage activations come out too, so a mismatch localises instead of being bisected
by hand.

  python3 scripts/krea2_vae_fixture.py --vae <qwen_image_vae.safetensors> --out <fixture.safetensors>
"""

import argparse
import pathlib

import torch
from diffusers import AutoencoderKLWan
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from safetensors.torch import load_file, save_file

# A latent small enough to ship and large enough that the mid block's attention has real work: 48x48
# latents decode to 384x384 pixels at this autoencoder's eight pixels per latent.
LATENT_H, LATENT_W = 48, 48


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    converted = convert_wan_vae_to_diffusers(load_file(str(args.vae)))
    model = AutoencoderKLWan()
    missing, unexpected = model.load_state_dict(converted, strict=False)
    if missing or unexpected:
        raise SystemExit(f"the conversion left {len(missing)} missing and {len(unexpected)} unexpected keys")
    model = model.to(dtype=torch.float32).eval()
    cfg = model.config
    print(f"z_dim={cfg.z_dim} base_dim={cfg.base_dim} dim_mult={cfg.dim_mult} "
          f"res_blocks={cfg.num_res_blocks} temperal_downsample={cfg.temperal_downsample}")

    gen = torch.Generator(device="cpu").manual_seed(11)
    mult = list(cfg.dim_mult)
    # Where each encoder stage ends in the flat `down_blocks` list: after its resample, except the
    # last stage, which has none.
    stage_end = [s * (cfg.num_res_blocks + 1) + cfg.num_res_blocks - (1 if s == len(mult) - 1 else 0)
                 for s in range(len(mult))]
    # The DiT's own latent space, which is what tela's decoder takes.
    latent = torch.randn(1, cfg.z_dim, LATENT_H, LATENT_W, generator=gen)

    mean = torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1)
    std = torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1)
    scaled = latent.unsqueeze(2) * std + mean

    captured = {}

    def keep(name):
        def hook(_module, _inputs, out):
            captured[name] = (out[0] if isinstance(out, tuple) else out).detach()

        return hook

    decoder = model.decoder
    decoder.conv_in.register_forward_hook(keep("dec.conv_in"))
    decoder.mid_block.register_forward_hook(keep("dec.mid"))
    for index, block in enumerate(decoder.up_blocks):
        block.register_forward_hook(keep(f"dec.up.{index}"))
    model.post_quant_conv.register_forward_hook(keep("dec.post_quant"))

    encoder = model.encoder
    encoder.conv_in.register_forward_hook(keep("enc.conv_in"))
    for index, end in enumerate(stage_end):
        encoder.down_blocks[end].register_forward_hook(keep(f"enc.down.{index}"))
    encoder.mid_block.register_forward_hook(keep("enc.mid"))
    encoder.conv_out.register_forward_hook(keep("enc.head"))
    model.quant_conv.register_forward_hook(keep("enc.quant"))

    # A deterministic image with structure the convolutions can bite on, rather than pure noise:
    # noise alone leaves the attention block averaging a flat field.
    pixels = LATENT_H * 8
    ys, xs = torch.meshgrid(torch.arange(pixels), torch.arange(pixels), indexing="ij")
    ramp = ((xs // 16 + ys // 16) % 2).float()
    rgb_in = torch.stack([ramp, 1.0 - ramp, ((xs + ys) % 251).float() / 250.0])
    rgb_in = (rgb_in * 255.0).round().clamp(0, 255).to(torch.uint8).unsqueeze(0)
    normalised = rgb_in.float().div(127.5).sub(1.0).unsqueeze(2)

    with torch.no_grad():
        posterior = model.encode(normalised, return_dict=False)[0]
        encoded = ((posterior.mode() - mean) / std)[:, :, 0]
        image = model.decode(scaled, return_dict=False)[0][:, :, 0]

    rgb = ((image.clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)

    tensors = {
        "input.latent": latent.contiguous(),
        "output.rgb": rgb.contiguous(),
        "input.rgb": rgb_in.contiguous(),
        "output.latent": encoded.contiguous(),
    }
    for name, value in captured.items():
        # Everything the decoder passes around is `(B, C, T, H, W)` with one frame.
        tensors[f"stage.{name}"] = value[:, :, 0].float().contiguous()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(f"wrote {args.out}")
    for name in sorted(tensors):
        t = tensors[name]
        print(f"  {name:24s} {tuple(t.shape)}  absmax={t.float().abs().max().item():.6f}")


if __name__ == "__main__":
    main()
