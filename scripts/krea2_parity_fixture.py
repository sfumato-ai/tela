"""Dump a miniature Krea 2 forward as a parity fixture for the tela C++ port.

Weights are stored in bf16 (what tela loads); the reference runs in fp32 so the stored activations
are a high-precision oracle, and the C++ side's bf16 error is measured against them. Per-block
outputs are captured so a mismatch localises to one layer instead of the whole stack.

The flat-name mapping is not guessed: `--check <real checkpoint>` asserts that the names this
script writes are exactly the names the shipped Krea 2 checkpoint uses, once block indices are
normalised. A rename that drifts fails here rather than halfway through a 28-block port.

Two forwards are dumped. The first pads the text to seven tokens and passes the key-padding mask,
the way the reference pipeline does when it batches prompts of different lengths. The second passes
only the five real tokens and no mask at all, which is what tela does -- it encodes one prompt, so
it has nothing to pad. The script asserts the two agree on the output, which is what licenses tela
not implementing a key-padding mask: a padded row is excluded as a key everywhere and its own lane
is dropped at the output slice, so leaving it out is the same arithmetic. The unpadded run's
activations are stored under `nopad.` and are the oracle the C++ port is measured against.
"""

import argparse
import json
import math
import re
import struct

import os

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from safetensors.torch import save_file

OUT = os.environ.get("OUT", "krea2_block_fixture.safetensors")

CFG = dict(
    in_channels=16,
    # Four, not two: a block that reads the wrong block's state still looks almost right with two of
    # them, and that bug shipped once already in the Qwen-Image port.
    num_layers=4,
    # The production head width, not a toy one: the rotary pairing, the attention kernel's
    # eight-channel loads and the axis tiling all live on this axis, so shrinking it is exactly
    # where a port would hide a bug. Four query heads over two key/value heads keeps the model
    # small while still exercising grouped-query attention the way the real 48/12 split does.
    attention_head_dim=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=96,
    timestep_embed_dim=64,
    # 256 over two heads, so the text tower's heads are 128 wide like the real 2560-over-20 tower
    # and like the image tower here -- the attention kernel is specialised per head width.
    text_hidden_dim=256,
    num_text_layers=3,
    text_num_attention_heads=2,
    text_num_key_value_heads=2,
    text_intermediate_size=80,
    num_layerwise_text_blocks=2,
    num_refiner_text_blocks=2,
    axes_dims_rope=(32, 48, 48),
    rope_theta=1000.0,
    norm_eps=1e-5,
)

# A 4x6 latent grid, and seven text tokens of which the last two are padding -- the real pipeline
# always passes a key-padding mask, so a fixture without one would not cover the mask at all.
LATENT_H, LATENT_W = 4, 6
TEXT_LEN, TEXT_VALID = 7, 5

# Two reference pictures on deliberately different grids, neither of them the target's: a packing
# that assumed one shape, or that reused the target's, would still pass against a single square ref.
REF_GRIDS = ((3, 5), (2, 2))


def position_ids(text_len, image_len):
    """Text rows carry no position; image rows carry the (t, h, w) latent-grid coordinate."""
    ids = torch.zeros(text_len + image_len, 3, dtype=torch.float32)
    ids[text_len:, 1] = torch.arange(LATENT_H).repeat_interleave(LATENT_W).float()
    ids[text_len:, 2] = torch.arange(LATENT_W).repeat(LATENT_H).float()
    return ids


def ref_position_ids(text_len, image_len, ref_grids, places=None, target_grid=None):
    """The reference span's rotary coordinates: each reference sits at frame index `i + 1` with its
    own height/width grid counted from zero, which is what tells it apart from the target when the
    two grids overlap.

    `places` says whether they overlap at all, one entry per reference. `aligned` leaves the grid on
    the target's own, which is what the adapters were trained on. `beside` shifts it to the right of
    the target and of any earlier `beside`, so it shares no position with the target and the model is
    free to re-pose what it reads. `bag` puts every token at the target's centre, so only the
    reference's content says anything."""
    rows = [position_ids(text_len, image_len)]
    places = places or ["aligned"] * len(ref_grids)
    th, tw = target_grid or (0, 0)
    beside_at = tw
    for index, ((h, w), place) in enumerate(zip(ref_grids, places)):
        ids = torch.zeros(h * w, 3, dtype=torch.float32)
        ids[:, 0] = float(index + 1)
        if place == "bag":
            ids[:, 1] = float((th - 1) // 2)
            ids[:, 2] = float((tw - 1) // 2)
        else:
            col0 = beside_at if place == "beside" else 0
            if place == "beside":
                beside_at += w
            ids[:, 1] = torch.arange(h).repeat_interleave(w).float()
            ids[:, 2] = torch.arange(w).repeat(h).float() + float(col0)
        rows.append(ids)
    return torch.cat(rows, dim=0)


def precompute_ref_kv(model, ref_tokens, timestep, ref_ids):
    """The references alone through the blocks at t = 0, keeping each block's keys and values.

    This is the pass the cached mode runs once before sampling. Nothing is recomputed here: the
    keys come out of the model's own projection and norm through a hook, and the rotation is the
    same `apply_rotary_emb` the attention processor calls, so what is dumped is what the reference
    implementation would hand to its attention.

    Each block's run is laid out the way tela's cache holds it: every key head's rows, then every
    value head's."""
    zero = model.time_embed(torch.zeros_like(timestep), dtype=ref_tokens.dtype)
    temb0 = model.time_mod_proj(F.gelu(zero, approximate="tanh"))
    h = model.img_in(ref_tokens)
    rotary = model.rotary_emb(ref_ids)

    runs = []
    for block in model.transformer_blocks:
        grab = {}
        hooks = [
            block.attn.to_k.register_forward_hook(lambda _m, _i, o: grab.__setitem__("k", o)),
            block.attn.to_v.register_forward_hook(lambda _m, _i, o: grab.__setitem__("v", o)),
        ]
        h = block(h, temb0, rotary, None)
        for hook in hooks:
            hook.remove()

        heads, dim = block.attn.num_kv_heads, block.attn.head_dim
        key = apply_rotary_emb(block.attn.norm_k(grab["k"].unflatten(-1, (heads, dim))), rotary,
                               sequence_dim=1)
        value = grab["v"].unflatten(-1, (heads, dim))
        # tela's kernel rotates channel `j` against `j + head_dim/2` where this rotates `2j`
        # against `2j + 1`, and it reorders the key projection once at load rather than per step.
        # So its cache holds the even channels then the odd ones. Values carry no rotation and are
        # not reordered, which is why only the keys are touched here.
        key = torch.cat([key[..., 0::2], key[..., 1::2]], dim=-1)
        runs.append(torch.cat([key[0].transpose(0, 1), value[0].transpose(0, 1)], dim=0))
    return torch.stack(runs)


def isolation_mask(total, split, device):
    """Reference rows attend only to each other; everything else attends to everything.

    This is what an adapter trained with ai-toolkit's `kv_cache` was shown, and it is also exactly
    what precomputing the references' keys and values once and appending them as extra keys
    computes -- the references never see the prompt or the noisy image either way, so their own
    states, and the keys that come off them, do not depend on the rest of the sequence."""
    mask = torch.ones(total, total, dtype=torch.bool, device=device)
    mask[split:, :split] = False
    return mask[None, None]


BOOSTS = (0.4, 2.5)  # the scene reference, then the subject -- the node's own default for a subject


def ref_boost_mask(total, split, ref_grids, boosts, device):
    """An additive bias of log(w) on what the image's rows read off each reference's keys.

    Adding log(w) before the softmax multiplies that key's share of it by w once it renormalizes.
    Only the image's own rows carry it: a weight every row saw equally would renormalize away, and
    the prompt's rows are not what a reference is being weighted for. Graded per reference, the last
    one being the subject and any earlier one the scene."""
    bias = torch.zeros(1, 1, total, total, dtype=torch.float32, device=device)
    at = split
    for (gh, gw), w in zip(ref_grids, boosts):
        tokens = gh * gw
        bias[:, :, TEXT_VALID:split, at:at + tokens] = math.log(max(w, 1e-4))
        at += tokens
    return bias


def forward_with_refs(model, hidden, ref_tokens, encoder, timestep, ids, split, mask=None):
    """The reference implementation's edit forward, built out of the stock modules.

    Nothing here is reimplemented: the block's modulation already broadcasts over the sequence, so
    handing it a per-token table instead of a per-batch one is all that conditioning the reference
    span at t = 0 takes. The target span keeps the step's own timestep, and the final layer sees
    that timestep for every row because the reference rows are dropped before it matters."""
    temb = model.time_embed(timestep, dtype=hidden.dtype)
    temb_mod = model.time_mod_proj(F.gelu(temb, approximate="tanh"))
    zero = model.time_embed(torch.zeros_like(timestep), dtype=hidden.dtype)
    zero_mod = model.time_mod_proj(F.gelu(zero, approximate="tanh"))

    text = model.txt_in(model.text_fusion(encoder, attention_mask=None))
    image = model.img_in(torch.cat([hidden, ref_tokens], dim=1))
    h = torch.cat([text, image], dim=1)
    total = h.shape[1]
    per_token = torch.cat(
        [temb_mod.expand(-1, split, -1), zero_mod.expand(-1, total - split, -1)], dim=1
    )

    rotary = model.rotary_emb(ids)
    for block in model.transformer_blocks:
        h = block(h, per_token, rotary, mask)
    h = h[:, text.shape[1] :]
    return model.final_layer(h, temb)[:, : hidden.shape[1]]


def build_inputs(device):
    image_len = LATENT_H * LATENT_W
    gen = torch.Generator(device="cpu").manual_seed(7)

    hidden = torch.randn(1, image_len, CFG["in_channels"], generator=gen)
    encoder = torch.randn(1, TEXT_LEN, CFG["num_text_layers"], CFG["text_hidden_dim"], generator=gen)

    mask = torch.zeros(1, TEXT_LEN, dtype=torch.bool)
    mask[0, :TEXT_VALID] = True

    return (
        hidden.to(device),
        encoder.to(device),
        torch.tensor([0.7], dtype=torch.float32, device=device),
        position_ids(TEXT_LEN, image_len).to(device),
        mask.to(device),
    )


# diffusers leaf -> the leaf the shipped checkpoint uses. Applied longest-first so `attn.norm_q`
# wins over a bare `norm_q` and `txt_in.linear_1` over `linear_1`.
LEAVES = {
    "attn.to_q.weight": "attn.wq.weight",
    "attn.to_k.weight": "attn.wk.weight",
    "attn.to_v.weight": "attn.wv.weight",
    "attn.to_gate.weight": "attn.gate.weight",
    "attn.to_out.0.weight": "attn.wo.weight",
    "attn.norm_q.weight": "attn.qknorm.qnorm.scale",
    "attn.norm_k.weight": "attn.qknorm.knorm.scale",
    "ff.gate.weight": "mlp.gate.weight",
    "ff.up.weight": "mlp.up.weight",
    "ff.down.weight": "mlp.down.weight",
    "norm1.weight": "prenorm.scale",
    "norm2.weight": "postnorm.scale",
}

ROOTS = {
    "img_in.weight": "first.weight",
    "img_in.bias": "first.bias",
    "time_embed.linear_1.weight": "tmlp.0.weight",
    "time_embed.linear_1.bias": "tmlp.0.bias",
    "time_embed.linear_2.weight": "tmlp.2.weight",
    "time_embed.linear_2.bias": "tmlp.2.bias",
    "time_mod_proj.weight": "tproj.1.weight",
    "time_mod_proj.bias": "tproj.1.bias",
    "txt_in.norm.weight": "txtmlp.0.scale",
    "txt_in.linear_1.weight": "txtmlp.1.weight",
    "txt_in.linear_1.bias": "txtmlp.1.bias",
    "txt_in.linear_2.weight": "txtmlp.3.weight",
    "txt_in.linear_2.bias": "txtmlp.3.bias",
    "text_fusion.projector.weight": "txtfusion.projector.weight",
    "final_layer.scale_shift_table": "last.modulation.lin",
    "final_layer.norm.weight": "last.norm.scale",
    "final_layer.linear.weight": "last.linear.weight",
    "final_layer.linear.bias": "last.linear.bias",
}


def to_flat(state):
    """Rename diffusers' parameters to the names the shipped Krea 2 checkpoint uses."""
    flat = {}
    for key, value in state.items():
        if key in ROOTS:
            flat[ROOTS[key]] = value
            continue

        name = key
        if name.startswith("transformer_blocks."):
            name = "blocks." + name[len("transformer_blocks.") :]
        elif name.startswith("text_fusion."):
            name = "txtfusion." + name[len("text_fusion.") :]

        # The per-block modulation table ships flattened; the final layer's ships as (2, hidden).
        if name.endswith(".scale_shift_table"):
            flat[name[: -len(".scale_shift_table")] + ".mod.lin"] = value.reshape(-1)
            continue

        for leaf in sorted(LEAVES, key=len, reverse=True):
            if name.endswith("." + leaf):
                name = name[: -len(leaf)] + LEAVES[leaf]
                break
        flat[name] = value
    return flat


def shapes_of(path):
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    header.pop("__metadata__", None)
    return header


def normalise(names):
    """Collapse block indices so a 4-block fixture compares against a 28-block checkpoint."""
    return {re.sub(r"\.(\d+)\.", ".N.", n) for n in names}


def check_names(flat, real_path):
    real = normalise(shapes_of(real_path))
    mine = normalise(flat)
    missing, extra = sorted(real - mine), sorted(mine - real)
    for n in missing:
        print(f"  checkpoint has, fixture does not: {n}")
    for n in extra:
        print(f"  fixture has, checkpoint does not: {n}")
    if missing or extra:
        raise SystemExit("flat-name mapping does not match the shipped checkpoint")
    print(f"  name check OK: {len(mine)} distinct leaf names match {real_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", default=None, help="a real Krea 2 checkpoint to verify names against")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1234)
    model = Krea2Transformer2DModel(**CFG).to(device=device, dtype=torch.float32).eval()

    # A freshly built model zeroes both the zero-centered norms (the model multiplies by
    # `1 + weight`) and the modulation tables. Left that way the per-block gates come out near zero,
    # every block is almost the identity, and the fixture would pass against a port that computed
    # the blocks wrong. Give both real values first.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("scale_shift_table"):
                p.normal_(0.0, 0.5)
            elif p.dim() == 1 and "norm" in name:
                p.normal_(0.0, 0.05)
        # Round every weight through bf16 so the C++ side starts from bit-identical values.
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))

    hidden, encoder, timestep, ids, mask = build_inputs(device)

    captured = {}

    def keep(name):
        def hook(_module, _inputs, out):
            captured[name] = out.detach() if torch.is_tensor(out) else out

        return hook

    for index, block in enumerate(model.transformer_blocks):
        block.register_forward_hook(keep(f"block_out.{index}"))
    for index, block in enumerate(model.text_fusion.layerwise_blocks):
        block.register_forward_hook(keep(f"txt_layerwise_out.{index}"))
    for index, block in enumerate(model.text_fusion.refiner_blocks):
        block.register_forward_hook(keep(f"txt_refiner_out.{index}"))

    model.time_embed.register_forward_hook(keep("stage.temb"))
    model.time_mod_proj.register_forward_hook(keep("stage.temb_mod"))
    model.text_fusion.register_forward_hook(keep("stage.text_fusion"))
    model.text_fusion.projector.register_forward_hook(keep("stage.text_projector"))
    model.txt_in.register_forward_hook(keep("stage.txt_in"))
    model.img_in.register_forward_hook(keep("stage.img_in"))
    model.rotary_emb.register_forward_hook(keep("stage.rotary_emb"))

    with torch.no_grad():
        out = model(
            hidden_states=hidden,
            encoder_hidden_states=encoder,
            timestep=timestep,
            position_ids=ids,
            encoder_attention_mask=mask,
            return_dict=False,
        )[0]

    # The run tela actually reproduces: the real tokens only, and no mask to carry.
    padded = dict(captured)
    captured.clear()
    trimmed = encoder[:, :TEXT_VALID].contiguous()
    trimmed_ids = position_ids(TEXT_VALID, LATENT_H * LATENT_W).to(device)
    with torch.no_grad():
        nopad_out = model(
            hidden_states=hidden,
            encoder_hidden_states=trimmed,
            timestep=timestep,
            position_ids=trimmed_ids,
            encoder_attention_mask=None,
            return_dict=False,
        )[0]

    gap = (out - nopad_out).abs().max().item()
    scale = out.abs().max().item()
    print(f"padded vs unpadded output: absmax gap {gap:.3e} against a signal of {scale:.3e}")
    # fp32 reductions over a differently sized key axis reassociate, so this is not bit-exact; it
    # has to be rounding, not structure. Anything larger means dropping the padding changed the
    # answer, and tela's no-mask shortcut would be wrong.
    if gap > 2e-4 * max(scale, 1.0):
        raise SystemExit(f"dropping the padding changed the output by {gap:.3e}; the no-mask path is unsound")

    nopad = {f"nopad.{k}": v for k, v in captured.items()}
    nopad["nopad.output.sample"] = nopad_out
    nopad["nopad.input.encoder_hidden_states"] = trimmed
    nopad["nopad.input.position_ids"] = trimmed_ids
    captured.clear()

    # The edit run: the same target and prompt with two reference pictures appended at t = 0.
    ref_len = sum(h * w for h, w in REF_GRIDS)
    ref_gen = torch.Generator(device="cpu").manual_seed(99)
    ref_tokens = torch.randn(1, ref_len, CFG["in_channels"], generator=ref_gen).to(device)
    ref_ids = ref_position_ids(TEXT_VALID, LATENT_H * LATENT_W, REF_GRIDS).to(device)
    split = TEXT_VALID + LATENT_H * LATENT_W
    with torch.no_grad():
        ref_out = forward_with_refs(model, hidden, ref_tokens, trimmed, timestep, ref_ids, split)
    ref_capture = {f"ref.{k}": v for k, v in captured.items()}
    ref_capture["ref.output.sample"] = ref_out
    ref_capture["ref.input.ref_tokens"] = ref_tokens
    ref_capture["ref.input.position_ids"] = ref_ids
    captured.clear()

    # The same edit under the isolation an adapter trained with `kv_cache` expects, which is the
    # path that precomputes the references' keys and values instead of carrying their rows.
    with torch.no_grad():
        cached_out = forward_with_refs(
            model, hidden, ref_tokens, trimmed, timestep, ref_ids, split,
            mask=isolation_mask(ref_ids.shape[0], split, device),
        )
    ref_capture["cached.output.sample"] = cached_out
    with torch.no_grad():
        ref_capture["cached.ref_kv"] = precompute_ref_kv(
            model, ref_tokens, timestep, ref_ids[split:]
        )
    captured.clear()

    # The same edit with the references weighted: the subject's keys counting for 2.5x what the
    # image reads off everything else, the scene's for 0.4x. An additive log-weight is what the
    # attention takes, so the bias rides in as a float mask -- SDPA adds a float mask to the logits.
    with torch.no_grad():
        boosted_out = forward_with_refs(
            model, hidden, ref_tokens, trimmed, timestep, ref_ids, split,
            mask=ref_boost_mask(ref_ids.shape[0], split, REF_GRIDS, BOOSTS, device),
        )
    ref_capture["boosted.output.sample"] = boosted_out
    captured.clear()

    # The scene kept on the target's grid and the subject moved beside it, which is the placement a
    # character sheet wants: sharing no position with the target leaves the model free to re-pose it.
    placed_ids = ref_position_ids(
        TEXT_VALID, LATENT_H * LATENT_W, REF_GRIDS,
        places=["aligned", "beside"], target_grid=(LATENT_H, LATENT_W),
    ).to(device)
    with torch.no_grad():
        placed_out = forward_with_refs(model, hidden, ref_tokens, trimmed, timestep, placed_ids, split)
    ref_capture["placed.output.sample"] = placed_out
    ref_capture["placed.input.position_ids"] = placed_ids
    captured.clear()

    # Isolation shifts the output only at one remove -- through the keys the target attends to --
    # so on four blocks it lands under bf16's own error and the output alone cannot tell the two
    # modes apart. The keys and values above are what actually pins the cached path down; this is
    # here to say so, and to catch a reference implementation where isolation did nothing at all.
    apart = (cached_out - ref_out).abs().max().item()
    print(f"isolating the references moved the output by absmax {apart:.3e} (under bf16 noise)")
    if apart == 0.0:
        raise SystemExit("isolation changed nothing at all; the mask cannot be reaching attention")

    # A reference span that changed nothing would make the whole fixture vacuous.
    moved = (ref_out - nopad_out).abs().max().item()
    print(f"reference span moved the output by absmax {moved:.3e} against {scale:.3e}")
    if moved < 1e-3 * max(scale, 1.0):
        raise SystemExit("the reference span did not change the output; the fixture proves nothing")
    captured.update(padded)
    captured.update(nopad)
    captured.update(ref_capture)

    flat = to_flat(model.state_dict())
    if args.check:
        check_names(flat, args.check)

    tensors = {k: v.detach().to(torch.bfloat16).cpu() for k, v in flat.items()}
    tensors["input.hidden_states"] = hidden.cpu()
    tensors["input.encoder_hidden_states"] = encoder.cpu()
    tensors["input.timestep"] = timestep.cpu()
    tensors["input.position_ids"] = ids.to(torch.int32).cpu()
    tensors["input.encoder_attention_mask"] = mask.to(torch.uint8).cpu()
    tensors["output.sample"] = out.float().cpu()
    for name, value in captured.items():
        # Cloned: the last refiner block's output *is* the text-fusion output, and safetensors
        # refuses to write two names onto one buffer.
        if torch.is_tensor(value):
            tensors[name] = value.float().cpu().clone()
        elif isinstance(value, tuple) and all(torch.is_tensor(v) for v in value):
            # The rotary table comes back as a (cos, sin) pair.
            for part, v in zip(("cos", "sin"), value):
                tensors[f"{name}.{part}"] = v.float().cpu()

    meta = {
        "config": json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in CFG.items()}),
        "latent_h": str(LATENT_H),
        "latent_w": str(LATENT_W),
        "text_len": str(TEXT_LEN),
        "text_valid": str(TEXT_VALID),
        "ref_grids": json.dumps([list(g) for g in REF_GRIDS]),
    }
    save_file(tensors, args.out, metadata=meta)

    print(f"wrote {args.out}")
    print(f"  tensors       = {len(tensors)}")
    print(f"  joint seq len = {captured['block_out.0'].shape[1]}")
    print(f"  output.sample = {tuple(out.shape)}  absmax={out.abs().max():.6f}")
    for name in sorted(tensors):
        if name.startswith(("stage.", "block_out.", "txt_", "nopad.")):
            t = tensors[name]
            print(f"  {name:<26} {tuple(t.shape)}  absmax={t.abs().max():.6f}")


if __name__ == "__main__":
    main()
