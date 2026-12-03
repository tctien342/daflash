#!/usr/bin/env python3
"""Build the non-square mtmd text fixture and score exactly matching prompts."""

import argparse
import ast
import hashlib
import math
from pathlib import Path
import re
import struct
import zlib


TEMPLATE_DIGEST = "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce"
QUESTION = "What color is the large shape?"
MARKER = "<__media__>"
IMAGE_TEMPLATE = "<|vision_start|><|image_pad|><|vision_end|>"
VOCAB = 248_320
GATE = 1e-5


def template(shard):
    # The pinned first shard contains only metadata. Verify the identity of
    # this exact string, rather than reproducing the template in Python.
    raw = shard.read_bytes()
    key = b"tokenizer.chat_template"
    begin = raw.index(key) + len(key)
    kind, size = struct.unpack_from("<IQ", raw, begin)
    encoded = raw[begin + 12:begin + 12 + size]
    if kind != 8 or hashlib.sha256(encoded).hexdigest() != TEMPLATE_DIGEST:
        raise ValueError("unexpected embedded chat template")
    return encoded.decode("utf-8")


def write_png(path, width, height):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend((240, 30, 30) if 6 <= x < width - 6 and 6 <= y < height - 6 else (250, 250, 250))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def fixture(shard, directory):
    from jinja2 import Environment, StrictUndefined

    env = Environment(undefined=StrictUndefined)
    rendered = env.from_string(template(shard)).render(
        messages=[{"role": "user", "content": [
            {"type": "image", "image": "inline"}, {"type": "text", "text": QUESTION},
        ]}],
        tools=[], add_vision_id=False, add_generation_prompt=True,
    )
    if rendered.count(IMAGE_TEMPLATE) != 1:
        raise ValueError("expected exactly one image marker")
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "prompt.txt").write_text(rendered.replace(IMAGE_TEMPLATE, MARKER), encoding="utf-8")
    (directory / "question.txt").write_text(QUESTION, encoding="utf-8")
    write_png(directory / "image.png", 96, 64)


def read_logits(path):
    raw = path.read_bytes()
    if len(raw) != 4 * VOCAB:
        raise ValueError(f"{path}: expected one full logits vector")
    row = struct.unpack(f"<{VOCAB}f", raw)
    if not all(map(math.isfinite, row)):
        raise ValueError(f"{path}: nonfinite logits")
    return row


def trace(text):
    count = re.search(r"^prompt n_tokens=(\d+) n_pos=(\d+)$", text, re.M)
    if count is None:
        raise ValueError("missing prompt cell count/position trace")
    ids = re.findall(r"^greedy (\d+) id=(\d+)\b", text, re.M)
    if [int(i) for i, _ in ids] != list(range(len(ids))):
        raise ValueError("incomplete greedy trace")
    return tuple(map(int, count.groups())), [int(id_) for _, id_ in ids]


def compare(args):
    reference_trace = args.reference_log.read_text(encoding="utf-8")
    candidate_trace = args.candidate_log.read_text(encoding="utf-8")
    reference, ref_ids = trace(reference_trace)
    candidate, ids = trace(candidate_trace)
    if reference != candidate:
        raise ValueError(f"prompt cell/position mismatch: {candidate} vs {reference}")
    for chunk, tag in [(0, "prefix"), (2, "suffix")]:
        ref = re.search(rf"^chunk {chunk} n=(\d+) ids=([\d ]*)$", reference_trace, re.M)
        got = re.search(rf"^{tag} (\[[^\n]*\])$", candidate_trace, re.M)
        tokens = list(map(int, ref[2].split())) if ref is not None else []
        if ref is None or len(tokens) != int(ref[1]) or got is None or tokens != ast.literal_eval(got[1]):
            raise ValueError(f"{tag} IDs differ or are absent")
    oracle = read_logits(args.reference_logits)
    rust = read_logits(args.candidate_logits)
    scale = math.fsum(x * x for x in oracle)
    error = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(oracle, rust, strict=True)) / scale)
    print(f"prompt n_tokens={reference[0]} n_pos={reference[1]}")
    print(f"first logits relative L2={error:.9g} limit={GATE:g}")
    if args.gate == "same-operands":
        return error <= GATE
    print(f"reference first 8: {ref_ids[:8]}")
    print(f"Rust first 8:      {ids[:8]}")
    return len(ids) >= 8 and len(ref_ids) >= 8 and ids[:8] == ref_ids[:8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    gen = modes.add_parser("fixture")
    gen.add_argument("shard", type=Path)
    gen.add_argument("directory", type=Path)
    score = modes.add_parser("compare")
    score.add_argument("gate", choices=["same-operands", "greedy"])
    for kind in ("reference", "candidate"):
        score.add_argument(f"{kind}_log", type=Path)
        score.add_argument(f"{kind}_logits", type=Path)
    args = parser.parse_args()
    if args.mode == "fixture":
        fixture(args.shard, args.directory)
    elif not compare(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
