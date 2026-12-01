#!/usr/bin/env python3
"""Write a tiny, synthetic qwen2 GGUF with F32 tensors, using no third-party packages.

This exists only to exercise the qfn-logits runner end to end (batch API, one token per
process call, full-vocab f32le output, greedy tie-break). It is NOT model evidence and its
weights are deterministic pseudo-random noise.
"""
import struct
import sys

MAGIC = 0x46554747  # "GGUF"
VERSION = 3
F32 = 0

def s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def kv_u32(key, value):
    return s(key) + struct.pack("<II", 4, value)

def kv_f32(key, value):
    return s(key) + struct.pack("<If", 6, value)

def kv_bool(key, value):
    return s(key) + struct.pack("<IB", 7, 1 if value else 0)

def kv_str(key, value):
    return s(key) + struct.pack("<I", 8) + s(value)

def kv_arr_str(key, values):
    out = s(key) + struct.pack("<IIQ", 9, 8, len(values))
    for v in values:
        out += s(v)
    return out

def kv_arr_i32(key, values):
    out = s(key) + struct.pack("<IIQ", 9, 5, len(values))
    for v in values:
        out += struct.pack("<i", v)
    return out

class Lcg:
    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_f32(self, scale=0.5):
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        u = self.state / 4294967296.0
        return (u * 2.0 - 1.0) * scale

def main(path):
    n_vocab, n_embd, n_head, n_head_kv, n_ff = 128, 8, 1, 1, 16
    n_embd_kv = n_embd * n_head_kv // n_head
    layer = 0
    tensors = [
        ("token_embd.weight",     [n_embd, n_vocab]),
        ("output_norm.weight",    [n_embd]),
        ("output.weight",         [n_embd, n_vocab]),
        (f"blk.{layer}.attn_norm.weight", [n_embd]),
        (f"blk.{layer}.attn_q.weight",    [n_embd, n_embd]),
        (f"blk.{layer}.attn_k.weight",    [n_embd, n_embd_kv]),
        (f"blk.{layer}.attn_v.weight",    [n_embd, n_embd_kv]),
        (f"blk.{layer}.attn_output.weight", [n_embd, n_embd]),
        (f"blk.{layer}.ffn_norm.weight",  [n_embd]),
        (f"blk.{layer}.ffn_gate.weight",  [n_embd, n_ff]),
        (f"blk.{layer}.ffn_up.weight",    [n_embd, n_ff]),
        (f"blk.{layer}.ffn_down.weight",  [n_ff, n_embd]),
    ]
    norm_names = {"output_norm.weight", f"blk.{layer}.attn_norm.weight", f"blk.{layer}.ffn_norm.weight"}

    tokens = [f"<t{i:03d}>" for i in range(n_vocab)]
    kvs = b"".join([
        kv_str("general.architecture", "qwen2"),
        kv_str("general.name", "qfn-logits synthetic smoke"),
        kv_u32("qwen2.block_count", 1),
        kv_u32("qwen2.context_length", 64),
        kv_u32("qwen2.embedding_length", n_embd),
        kv_u32("qwen2.feed_forward_length", n_ff),
        kv_u32("qwen2.attention.head_count", n_head),
        kv_u32("qwen2.attention.head_count_kv", n_head_kv),
        kv_u32("qwen2.rope.dimension_count", n_embd),
        kv_f32("qwen2.rope.freq_base", 10000.0),
        kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_str("tokenizer.ggml.merges", []),
        kv_arr_i32("tokenizer.ggml.token_type", [1] * n_vocab),
        kv_u32("tokenizer.ggml.bos_token_id", 0),
        kv_u32("tokenizer.ggml.eos_token_id", 1),
        kv_bool("tokenizer.ggml.add_bos_token", False),
    ])

    # Data blobs: deterministic noise, norms near 1 so activations stay finite.
    rng = Lcg(1234)
    blobs = []
    offset = 0
    infos = []
    for name, dims in tensors:
        count = 1
        for d in dims:
            count *= d
        if name in norm_names:
            values = [1.0 + 0.05 * rng.next_f32() for _ in range(count)]
        else:
            values = [rng.next_f32(0.2) for _ in range(count)]
        blob = struct.pack("<%df" % count, *values)
        infos.append((name, dims, F32, offset))
        blobs.append(blob)
        offset += len(blob)

    align = 32
    header = struct.pack("<IIQQ", MAGIC, VERSION, len(infos), 18) + kvs
    for name, dims, dtype, toff in infos:
        header += s(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", dtype, toff)
    pad = (-len(header)) % align
    header += b"\x00" * pad
    data = b"".join(blobs)

    with open(path, "wb") as f:
        f.write(header)
        f.write(data)
    print(f"wrote {path}: {len(header)} header + {len(data)} data = {len(header) + len(data)} bytes, {len(infos)} tensors")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tiny-qwen2.gguf")
