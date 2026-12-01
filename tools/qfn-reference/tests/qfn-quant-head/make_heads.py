"""Replace only the head of the exact preserved qfn-f32 base fixture."""
from math import copysign, floor, prod
from struct import iter_unpack, pack, unpack

from make_gguf import EMB, VOCAB, metadata, string, tensors

HEAD = "output.weight"


def f32(x):
    return unpack("<f", pack("<f", x))[0]


def q8_head(raw):
    # Pinned GGML quantize_row_q8_0_ref (for weights, not activation conversion).
    result = bytearray()
    for (row,) in iter_unpack(f"<{EMB * 4}s", raw):
        values = unpack(f"<{EMB}f", row)
        d = f32(max(map(abs, values)) / 127)
        inv = f32(1 / d) if d else 0.0
        scaled = [f32(v * inv) for v in values]
        quants = [int(copysign(floor(abs(x) + 0.5), x)) for x in scaled]
        result.extend(pack(f"<e{EMB}b", d, *quants))
    return bytes(result)


def layout(head_type):
    entries, kv = list(tensors()), metadata()
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(entries), len(kv)) + b"".join(kv))
    ranges = {}
    end = 0
    for name, shape in entries:
        start = end + (-end % 32)
        dtype = head_type if name == HEAD else 0
        if name == HEAD and shape != (32, 64):
            raise ValueError("expected one Q8_0 block per head row")
        end = start + (VOCAB * 34 if dtype == 8 else prod(shape) * 4)
        header.extend(string(name) + pack(f"<I{len(shape)}QIQ", len(shape), *shape, dtype, start))
        ranges[name] = slice(start, end)
    header.extend(bytes(-len(header) % 32))
    return bytes(header), ranges, end


def write_fixtures(directory, base):
    base_header, base_ranges, size = layout(0)
    data = base[len(base_header):]
    if not base.startswith(base_header) or len(data) != size:
        raise ValueError("preserved base does not match the qfn-f32 generator layout")
    packed = q8_head(data[base_ranges[HEAD]])
    identity = pack(f"<{VOCAB * EMB}f", *(float(r == c) for r in range(VOCAB) for c in range(EMB)))
    with (directory / "base.gguf").open("xb") as file:
        file.write(base)
    for name, dtype, head in (("q8_head", 8, packed), ("identity_head", 0, identity)):
        header, ranges, size = layout(dtype)
        payload = bytearray(size)
        for tensor, dest in ranges.items():
            weight = head if tensor == HEAD else data[base_ranges[tensor]]
            if len(weight) != dest.stop - dest.start:
                raise ValueError(f"wrong packed length for {tensor}")
            payload[dest] = weight
        with (directory / f"{name}.gguf").open("xb") as file:
            file.write(header)
            file.write(payload)
    with (directory / "output.weight.q8_0").open("xb") as file:
        file.write(packed)
    return len(base_ranges)
