#!/usr/bin/env python3
"""Generate the two AUX-05 inputs or score their whole-image embeddings."""

import argparse
import array
import hashlib
import math
from pathlib import Path
import re
import sys

WIDTH, HEIGHT = 397, 277
MIN_TOKENS, MAX_TOKENS = 64, 96
# Pinned smart resize: 352 x 256, with one token per 32 x 32 pixels.
VALUES = 88 * 2560


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    a = bytearray()
    b = bytearray()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            a.extend((
                (3 * x + 11 * y + x * y // 53) % 256,
                (5 * x + 7 * y + (x // 23) * 59) % 256,
                (13 * x + 2 * y + (y // 31) * 61) % 256,
            ))
            b.extend((
                (x ^ (3 * y) ^ ((x + 2 * y) // 17) * 31) % 256,
                (2 * x + 9 * y + (x // 17) * (y // 11)) % 256,
                (7 * x - 3 * y + (x // 7) * 43) % 256,
            ))
    for name, image in zip("ab", (a, b)):
        (folder / f"{name}.rgb").write_bytes(image)
        print(f"{name}.rgb {hashlib.sha256(image).hexdigest()}")
    print(f"RGB8 {WIDTH}x{HEIGHT} image tokens min={MIN_TOKENS} max={MAX_TOKENS}")


def generate_bench(folder):
    generate(folder)
    for side in (256, 512, 1024):
        tokens = side * side // 1024
        image = bytes((x * 13 + y * 17 + c * 29 + x * y // 61) & 255
                      for y in range(side) for x in range(side) for c in range(3))
        (folder / f"{tokens}.rgb").write_bytes(image)
        if tokens == 1024:
            (folder / "large.rgb").write_bytes(image)
        print(f"{tokens}.rgb {side}x{side} {hashlib.sha256(image).hexdigest()}")


def read_embedding(path):
    data = path.read_bytes()
    if len(data) != VALUES * 4:
        raise ValueError(f"{path}: expected 88 x 2560 f32le values, found {len(data)} bytes")
    values = array.array("f", data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path}: non-finite embedding")
    return values


def rel_l2(ref, other):
    norm = math.fsum(x * x for x in ref)
    if not norm:
        raise ValueError("zero reference norm")
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(ref, other, strict=True)) / norm)


def score(folder):
    keys = []
    errors = []
    for name in "ab":
        primary = read_embedding(folder / f"{name}.primary.f32le")
        control = read_embedding(folder / f"{name}.control.f32le")
        candidate = read_embedding(folder / f"{name}.rust.f32le")
        key = (folder / f"{name}.cache-key").read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError(f"{name}: invalid SHA-256 cache key")
        keys.append(key)
        spread = rel_l2(primary, control)
        observed = rel_l2(primary, candidate)
        limit = max(1e-3, 1.25 * spread)
        ok = observed <= limit
        print(f"{name}: control={spread:.8g} rust={observed:.8g} limit={limit:.8g} key={key} pass={ok}")
        if not ok:
            errors.append(f"{name}: exceeds the whole-image rel-L2 gate")
    if keys[0] == keys[1]:
        errors.append("different media yielded identical keys")
    if errors:
        raise ValueError("; ".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "bench-inputs", "score"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        {"generate": generate, "bench-inputs": generate_bench, "score": score}[args.command](args.folder)
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
