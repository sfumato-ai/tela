"""tela's counter-based noise, as a reference for parity scripts.

Mirrors native/src/models/common/noise.cpp exactly: Philox 4x32-10 turned into standard normals by
Box-Muller, in float32 throughout. tests/cpu/noise.cpp checks the two against each other.
"""

import numpy as np

_MASK = np.uint64(0xFFFFFFFF)


def _philox(index: int, stream: int, seed: int) -> list[int]:
    c = [index & 0xFFFFFFFF, (index >> 32) & 0xFFFFFFFF, stream & 0xFFFFFFFF, 0]
    k0, k1 = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
    for _ in range(10):
        p0 = 0xD2511F53 * c[0]
        p1 = 0xCD9E8D57 * c[2]
        c = [
            ((p1 >> 32) ^ c[1] ^ k0) & 0xFFFFFFFF,
            p1 & 0xFFFFFFFF,
            ((p0 >> 32) ^ c[3] ^ k1) & 0xFFFFFFFF,
            p0 & 0xFFFFFFFF,
        ]
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c


def _box_muller(radius_word: int, angle_word: int) -> tuple[np.float32, np.float32]:
    u = (np.float32(radius_word >> 9) + np.float32(0.5)) * np.float32(2.0**-23)
    angle = np.float32(angle_word >> 8) * np.float32(2.0**-24) * np.float32(2.0) * np.float32(np.pi)
    radius = np.sqrt(np.float32(-2.0) * np.log(u, dtype=np.float32), dtype=np.float32)
    return radius * np.cos(angle, dtype=np.float32), radius * np.sin(angle, dtype=np.float32)


def normal(count: int, seed: int, stream: int = 0) -> np.ndarray:
    """`count` standard normals, bit-identical to tela::noise::normal(count, seed, stream)."""
    out = np.empty(count, dtype=np.float32)
    for i in range(0, count, 4):
        w = _philox(i // 4, stream, seed)
        z = [*_box_muller(w[0], w[1]), *_box_muller(w[2], w[3])]
        for j in range(min(4, count - i)):
            out[i + j] = z[j]
    return out
