"""Generate reduced qwen4exp weights, not an implementation of inference."""
from hashlib import sha256
from math import prod
from struct import pack

TOKENS = (7, 3, 11, 7, 5, 19, 2, 22, 7, 13, 3, 5)
VOCAB = CTX = 64
LAYERS, EMB, HC, RANK = 48, 32, 4, 4
Q, KV, INDEX, D = 4, 2, 2, 16
K_GROUPS, V_HEADS, KERNEL = 2, 4, 4
EXPERTS, USED, FF = 4, 2, 16
RATIO = BUDGET = 4
MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
HEAD_SIZES = tuple(17 + 2 * i for i in range(16))
VARIANTS = {
    "base": None,
    "gdn": "blk.0.ssm_out.weight",
    "qsa": "blk.3.attn_output.weight",
    "hc": "blk.0.hc_attn_inject.weight",
    "routed": "blk.0.ffn_down_exps.weight",
    "shared": "blk.0.ffn_down_shexp.weight",
    "ple": "blk.1.ple_conv1d.weight",
    "output": "output.weight",
}


def string(value):
    raw = value.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def metadata():
    items = []

    def add(key, type_id, payload):
        items.append(string(key) + pack("<I", type_id) + payload)

    def array(key, values, type_id, fmt):
        add(key, 9, pack("<IQ", type_id, len(values)) + pack(f"<{len(values)}{fmt}", *values))

    add("general.architecture", 8, string("qwen4exp"))
    add("general.name", 8, string("DaFlash reduced QFN F32 differential"))
    add("general.file_type", 4, pack("<I", 0))
    for key, value in {
        "block_count": LAYERS, "context_length": CTX, "embedding_length": EMB,
        "attention.head_count": Q, "attention.head_count_kv": KV,
        "attention.key_length": D, "attention.value_length": D,
        "attention.indexer.head_count": INDEX, "attention.indexer.key_length": D,
        "attention.indexer.top_k": BUDGET, "full_attention_interval": 4,
        "rope.dimension_count": 8, "hyper_connection.count": HC,
        "hyper_connection.low_rank": RANK, "ssm.conv_kernel": KERNEL,
        "ssm.inner_size": D * V_HEADS, "ssm.state_size": D,
        "ssm.time_step_rank": V_HEADS, "ssm.group_count": K_GROUPS,
        "feed_forward_length": FF, "expert_feed_forward_length": FF,
        "expert_shared_feed_forward_length": FF, "expert_count": EXPERTS,
        "expert_used_count": USED, "embedding_length_per_layer_input": EMB // 16,
        "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": KERNEL,
        "ple.eos_token_id": 5, "ple.image_token_id": 63,
    }.items():
        add(f"qwen4exp.{key}", 4, pack("<I", value))
    for key, value in {"attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 10_000_000.0}.items():
        add(f"qwen4exp.{key}", 6, pack("<f", value))
    array("qwen4exp.rope.dimension_sections", (2, 1, 1, 0), 4, "I")
    array("qwen4exp.attention.compress_ratios", [0, 0, 0, RATIO] * (LAYERS // 4), 4, "I")
    array("qwen4exp.ple.layers", (1,), 4, "I")
    array("qwen4exp.ple.layer_multipliers", MULTIPLIERS, 10, "Q")
    array("qwen4exp.ple.head_offsets", tuple(sum(HEAD_SIZES[:i]) for i in range(16)), 10, "Q")
    array("qwen4exp.ple.head_vocab_sizes", HEAD_SIZES, 10, "Q")
    add("tokenizer.ggml.model", 8, string("gpt2"))
    add("tokenizer.ggml.tokens", 9, pack("<IQ", 8, VOCAB) + b"".join(string(f"<t{i:02d}>") for i in range(VOCAB)))
    add("tokenizer.ggml.merges", 9, pack("<IQ", 8, 0))
    array("tokenizer.ggml.token_type", [1] * VOCAB, 5, "i")
    add("tokenizer.ggml.bos_token_id", 4, pack("<I", 0))
    add("tokenizer.ggml.eos_token_id", 4, pack("<I", 2))
    add("tokenizer.ggml.add_bos_token", 7, pack("<B", 0))
    return items


def tensors():
    hc = EMB * HC
    yield "token_embd.weight", (EMB, VOCAB)
    yield "output.weight", (EMB, VOCAB)
    yield "per_layer_token_embd.weight", (EMB // 16, sum(HEAD_SIZES))
    yield "output_hc_norm.weight", (hc,)
    yield "output_hc_down.weight", (hc, RANK)
    yield "output_hc_up.weight", (RANK, hc)
    for i in range(LAYERS):
        for kind in ("attn", "ffn"):
            for name, shape in (
                ("norm", (hc,)), ("down", (hc, RANK)),
                ("up", (RANK, hc)), ("inject", (hc, HC)),
            ):
                yield f"blk.{i}.hc_{kind}_{name}.weight", shape
        block = {
            "ffn_gate_inp.weight": (EMB, EXPERTS),
            "ffn_gate_exps.weight": (EMB, FF, EXPERTS),
            "ffn_up_exps.weight": (EMB, FF, EXPERTS),
            "ffn_down_exps.weight": (FF, EMB, EXPERTS),
            "ffn_gate_inp_shexp.weight": (EMB,),
            "ffn_gate_shexp.weight": (EMB, FF),
            "ffn_up_shexp.weight": (EMB, FF),
            "ffn_down_shexp.weight": (FF, EMB),
        }
        if i % 4 == 3:
            block.update({
                "attn_q.weight": (EMB, 2 * Q * D), "attn_k.weight": (EMB, KV * D),
                "attn_v.weight": (EMB, KV * D), "attn_output.weight": (Q * D, EMB),
                "attn_q_norm.weight": (D,), "attn_k_norm.weight": (D,),
                "indexer.q_proj.weight": (EMB, INDEX * D), "indexer.k_proj.weight": (EMB, D),
                "indexer.q_norm.weight": (D,), "indexer.k_norm.weight": (D,),
            })
        else:
            conv = D * (2 * K_GROUPS + V_HEADS)
            block.update({
                "attn_qkv.weight": (EMB, conv), "attn_gate.weight": (EMB, D * V_HEADS),
                "ssm_alpha.weight": (EMB, V_HEADS), "ssm_beta.weight": (EMB, V_HEADS),
                "ssm_a": (V_HEADS,), "ssm_dt.bias": (V_HEADS,),
                "ssm_conv1d.weight": (KERNEL, conv), "ssm_norm.weight": (D,),
                "ssm_out.weight": (D * V_HEADS, EMB),
            })
        if i == 1:
            block.update({
                "ple_key.weight": (EMB, hc), "ple_value.weight": (EMB, EMB),
                "ple_norm_key.weight": (hc,), "ple_norm_query.weight": (hc,),
                "ple_norm_conv.weight": (hc,), "ple_conv1d.weight": (KERNEL, hc),
            })
        for name, shape in block.items():
            yield f"blk.{i}.{name}", shape


def weights(name, count):
    # Fixed dyadic values, independent per named tensor; do not depend on platform RNG.
    seed = int.from_bytes(sha256(name.encode()).digest()[:4], "little")
    center, denom = (0, 1024)
    if "norm" in name:
        center, denom = 1, 2048
    elif name.endswith(".ssm_a"):
        center, denom = -0.5, 1024
    elif name.startswith("token_embd.") or name.startswith("per_layer_token_embd.") or "conv1d" in name:
        denom = 512
    for _ in range(count):
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        yield center + ((seed >> 24) - 128) / denom


def write_models(root):
    entries = list(tensors())
    kv = metadata()
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(entries), len(kv)) + b"".join(kv))
    data = bytearray()
    ranges = {}
    for name, shape in entries:
        data.extend(bytes(-len(data) % 32))
        lo = len(data)
        header.extend(string(name) + pack(f"<I{len(shape)}QIQ", len(shape), *shape, 0, lo))
        count = prod(shape)
        data.extend(pack(f"<{count}f", *weights(name, count)))
        ranges[name] = (lo, len(data))
    header.extend(bytes(-len(header) % 32))
    for case, tensor in VARIANTS.items():
        with (root / f"{case}.gguf").open("xb") as file:
            file.write(header)
            if tensor is None:
                file.write(data)
            else:
                lo, hi = ranges[tensor]
                modified = data[lo:hi]
                for i in range(3, len(modified), 4):
                    modified[i] ^= 0x80  # F32 sign bit
                file.write(data[:lo])
                file.write(modified)
                file.write(data[hi:])
