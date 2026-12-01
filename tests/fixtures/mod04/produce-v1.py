#!/usr/bin/env python3
"""Serialize the frozen MOD-04 v1 input operands; no model execution."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import pack, unpack

HERE = Path(__file__).resolve().parent
PINNED_INPUTS = {
    "fixture-spec-v1.md": "b423bac3b21d458340dda3b72fef7d95bcf589d1d49a4f380c77df9afc3c6580",
    "operands-v1.json": "e4d665ab9a6cd756702f1db963c7496e4aa9982dfc2662a5dfc134eb9fcaba76",
}
ALIGN = 32
WIRE_TYPES = {"u32": 4, "i32": 5, "f32": 6, "bool": 7, "string": 8}


def checked_inputs():
    contents = {}
    for name, digest in PINNED_INPUTS.items():
        contents[name] = (HERE / name).read_bytes()
        if sha256(contents[name]).hexdigest() != digest:
            raise ValueError(f"preregistration input hash mismatch: {name}")
    spec = json.loads(contents["operands-v1.json"])
    if spec["schema"] != "daflash_mod04_moe_operands_v1":
        raise ValueError("wrong operand schema")
    return spec


def string(value):
    raw = value.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def f32(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"nonfinite or invalid float operand {value!r}")
    wire = pack("<f", 0 if value == 0 else value)
    if unpack("<f", wire)[0] != value:
        raise ValueError(f"operand not exactly representable in binary32: {value}")
    return wire


def scalar(kind, value):
    if kind == "string":
        return string(value)
    if kind == "f32":
        return f32(value)
    if kind == "bool" and type(value) is bool:
        return pack("<B", value)
    if kind in ("u32", "i32") and type(value) is int:
        return pack({"u32": "<I", "i32": "<i"}[kind], value)
    raise ValueError(f"unsupported metadata scalar: {kind} {value!r}")


def metadata_record(key, kind, value):
    if kind.endswith("[]"):
        element_kind = kind[:-2]
        encoded = pack("<IIQ", 9, WIRE_TYPES[element_kind], len(value))
        encoded += b"".join(scalar(element_kind, element) for element in value)
    else:
        encoded = pack("<I", WIRE_TYPES[kind]) + scalar(kind, value)
    return string(key) + encoded


def tensor_bytes(dims, nested, word):
    if not dims:
        return word(nested)
    if not isinstance(nested, list) or not dims[-1] or len(nested) != dims[-1]:
        raise ValueError(f"operand nesting does not match GGML extents {dims}")
    return b"".join(tensor_bytes(dims[:-1], row, word) for row in nested)


def f16(value):
    wire = pack("<e", value)
    if unpack("<e", wire)[0] != value:
        raise ValueError(f"operand not exactly representable in binary16: {value}")
    return wire


def tensors_b(spec):
    tensors = deepcopy(spec["tensors_a"])
    by_name = {name: values for name, _, _, values in tensors}
    for name, indexes, old, new in spec["revision_b_patches"]:
        target = by_name[name]
        for index in indexes[:-1]:
            target = target[index]
        last = indexes[-1]
        if f32(target[last]) != f32(old) or f32(old) == f32(new):
            raise ValueError(f"invalid patch {name}{indexes}")
        target[last] = new
    return tensors


def align(buf):
    buf.extend(bytes((-len(buf)) % ALIGN))


def encode(metadata, tensors):
    if metadata[2] != ["general.alignment", "u32", ALIGN]:
        raise ValueError("unexpected alignment declaration")
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for record in metadata:
        header.extend(metadata_record(*record))
    payload = bytearray()
    for name, dtype, dims, values in tensors:
        code, word = {"f32": (0, f32), "f16": (1, f16)}[dtype]
        align(payload)
        header.extend(string(name))
        header.extend(pack("<I", len(dims)))
        header.extend(pack(f"<{len(dims)}QIQ", *dims, code, len(payload)))
        payload.extend(tensor_bytes(dims, values, word))
    align(header)
    return bytes(header + payload)


def serialized_inputs():
    spec = checked_inputs()
    metadata = spec["metadata"]
    tensors = spec["tensors_a"]
    if any(dtype != "f32" for _, dtype, _, _ in tensors):
        raise ValueError("v1 positive fixtures require F32")
    a = encode(metadata, tensors)
    b = encode(metadata, tensors_b(spec))
    changed_words = sum(a[i:i + 4] != b[i:i + 4] for i in range(0, len(a), 4))
    if len(a) != len(b) or changed_words != 2:
        raise ValueError("revision pair must differ in two F32 words only")
    return {"moe-v1-a.gguf": a, "moe-v1-b.gguf": b, **negative_inputs(metadata, tensors, a)}


def negative_inputs(metadata, tensors, a):
    negatives = {}
    for label, key, replacement in (
        ("unknown-arch", "general.architecture", "daflash_mod04_bad"),
        ("unknown-schema", "daflash_mod04_moe.schema_version", 2),
        ("unknown-op", "daflash_mod04_moe.attention.operator", "unsupported_attention_ops"),
    ):
        mutated = encode([[k, t, replacement if k == key else v] for k, t, v in metadata], tensors)
        if len(mutated) != len(a) or mutated == a:
            raise ValueError(f"unexpected metadata mutation: {label}")
        negatives[f"reject-v1-{label}.gguf"] = mutated
    # Same payload bytes with the descriptor's input/output axes interchanged.
    shape = deepcopy(tensors)
    q = next(t for t in shape if t[0] == "blk.0.attn_q.weight")
    flat = [value for row in q[3] for value in row]
    q[2:4] = [[2, 4], [flat[i:i + 2] for i in range(0, len(flat), 2)]]
    negatives["reject-v1-wrong-shape.gguf"] = encode(metadata, shape)
    negatives["reject-v1-missing-tensor.gguf"] = encode(
        metadata, [t for t in tensors if t[0] != "blk.0.ffn_up_exps.weight"]
    )
    dtype = deepcopy(tensors)
    assert dtype[-1][0] == "output.weight"
    dtype[-1][1] = "f16"
    negatives["reject-v1-f16-head.gguf"] = encode(metadata, dtype)
    # The last tensor ends at EOF; its F32 payload has no trailing padding.
    first_head_byte = len(a) - len(tensor_bytes(tensors[-1][2], tensors[-1][3], f32))
    tampered = bytearray(a)
    tampered[first_head_byte] ^= 1
    negatives["reject-v1-tamper.gguf"] = bytes(tampered)
    negatives["reject-v1-truncated.gguf"] = a[:-1]
    return negatives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare existing bytes; do not write")
    args = parser.parse_args()
    try:
        for name, data in serialized_inputs().items():
            path = HERE / name
            if path.is_symlink():
                raise ValueError(f"refusing symlink output: {name}")
            if not args.check and not path.exists():
                with path.open("xb") as file:
                    file.write(data)
            if path.read_bytes() != data:
                raise ValueError(f"{name}: differs from deterministic v1 encoding (not overwritten)")
            print(f"{sha256(data).hexdigest()}  {len(data)} B  {name}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
