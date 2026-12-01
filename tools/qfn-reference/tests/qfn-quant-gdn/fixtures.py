"""Build one mixed-trunk GGUF and its exact F32 projection twin."""

import hashlib
import math
import struct

from make_gguf import metadata, string, tensors

PROJECTION = "blk.0.ssm_out.weight"
SHAPE = (64, 32)
F32, Q8_0 = 0, 8
ALIGN = 32
UNCHANGED = 1223


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def layouts(dtype):
    entries, kv = list(tensors()), metadata()
    require(len(entries) == UNCHANGED + 1 and len({n for n, _ in entries}) == len(entries),
            "unexpected synthetic tensor inventory")
    meta = struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(kv)) + b"".join(kv)
    header = bytearray(meta)
    ranges = {}
    end = 0
    for name, shape in entries:
        at = end + (-end % ALIGN)
        type_id = dtype if name == PROJECTION else F32
        if name == PROJECTION:
            require(shape == SHAPE, "unexpected GDN output shape")
        size = SHAPE[1] * (SHAPE[0] // 32) * 34 if type_id == Q8_0 else math.prod(shape) * 4
        end = at + size
        header.extend(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, type_id, at))
        ranges[name] = slice(at, end)
    header.extend(bytes(-len(header) % ALIGN))
    return bytes(header), ranges, end, meta


def packed_projection():
    packed = bytearray()
    for row in range(SHAPE[1]):
        for block in range(SHAPE[0] // 32):
            d = (17 + (13 * row + 7 * block) % 16) * 2 ** -15
            noise = hashlib.sha256(b"qfn-quant-gdn-v1" + bytes((row, block))).digest()
            qs = [(1 + v % 80) * (-1 if v & 128 else 1) for v in noise]
            packed.extend(struct.pack("<e32b", d, *qs))
    return bytes(packed)


def exact_twin(packed):
    values = [d * q for d, *qs in struct.iter_unpack("<e32b", packed) for q in qs]
    require(len(values) == math.prod(SHAPE) and all(0 < abs(v) <= 0.078125 for v in values),
            "projection shape or bound violated")
    twin = struct.pack(f"<{len(values)}f", *values)
    require(list(struct.unpack(f"<{len(values)}f", twin)) == values, "non-exact twin")
    return twin


def write_fixtures(directory, base):
    header, ranges, end, original_meta = layouts(F32)
    require(base[:len(header)] == header and len(base) == len(header) + end,
            "pinned base does not match established synthetic GGUF layout")
    original = {n: base[len(header) + s.start:len(header) + s.stop] for n, s in ranges.items()}
    packed = packed_projection()
    twin = exact_twin(packed)
    for label, dtype, payload in (("packed", Q8_0, packed), ("twin", F32, twin)):
        head, dest, size, meta = layouts(dtype)
        require(meta == original_meta, "metadata bytes differ")
        data = bytearray(size)
        for name, s in dest.items():
            weight = payload if name == PROJECTION else original[name]
            require(len(weight) == s.stop - s.start, f"incorrect length for {name}")
            data[s] = weight
        path = directory / f"{label}.gguf"
        with path.open("xb") as file:
            file.write(head + data)
        check = path.read_bytes()
        require(check[:len(head)] == head and len(check) == len(head) + size, f"bad layout: {label}")
        for name, s in dest.items():
            expected = payload if name == PROJECTION else original[name]
            require(check[len(head) + s.start:len(head) + s.stop] == expected,
                    f"payload differs: {label}: {name}")
    return {
        "tensor": PROJECTION, "shape": list(SHAPE), "block_lanes": 32, "blocks_per_row": 2,
        "metadata_bytes_sha256_including_gguf_prefix": sha(original_meta),
        "unchanged": {name: sha(raw) for name, raw in original.items() if name != PROJECTION},
        "base_projection_sha256": sha(original[PROJECTION]),
        "packed_projection": {"size": len(packed), "sha256": sha(packed)},
        "twin_projection": {"size": len(twin), "sha256": sha(twin)},
    }
