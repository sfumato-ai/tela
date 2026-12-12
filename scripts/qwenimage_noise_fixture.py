"""Dump tela_noise.normal draws for tests/cpu/noise.cpp. CPU only.

  python3 scripts/qwenimage_noise_fixture.py --out <fixture.safetensors>
"""

import argparse
import pathlib
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tela_noise  # noqa: E402

# (count, seed, stream): a count that is not a multiple of four, the pipeline's own stream, a large
# seed, and the empty draw.
CASES = [(4096, 42, 0), (17, 1489, 0), (1024, 0xDEADBEEFCAFEBABE, 3), (1, 7, 1)]


def _signed32(value: int) -> int:
    word = value & 0xFFFFFFFF
    return word - (1 << 32) if word >= (1 << 31) else word


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    tensors = {}
    meta = []
    for count, seed, stream in CASES:
        draw = tela_noise.normal(count, seed, stream)
        tensors[f"draw.{count}.{seed}.{stream}"] = torch.from_numpy(draw).contiguous()
        # tela's safetensors reader has no 64-bit integers, so a seed travels as two 32-bit words,
        # written signed because the table itself is int32.
        meta.append([count, stream, _signed32(seed), _signed32(seed >> 32)])
        print(f"count={count:6d} seed={seed:<22d} stream={stream} mean={draw.mean():+.6f} "
              f"std={draw.std():.6f} first={draw[0]:+.8f}")

    tensors["cases"] = torch.tensor(meta, dtype=torch.int32).contiguous()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
