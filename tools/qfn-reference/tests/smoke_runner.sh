#!/bin/sh
# End-to-end smoke of the qfn-logits mechanics on a synthetic model (NOT model evidence).
#
#   tests/smoke_runner.sh <path-to-qfn-logits> <private-workdir>
#
# Writes a tiny qwen2 GGUF with deterministic noise, checks CPU-only selftest, runs two explicit
# token IDs, then re-derives the greedy IDs from the f32le file with an independent Python argmax.
set -eu

BIN=${1:?usage: smoke_runner.sh <qfn-logits> <workdir>}
WORK=${2:?usage: smoke_runner.sh <qfn-logits> <workdir>}
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$WORK"

python3 "$HERE/make_tiny_gguf.py" "$WORK/tiny-qwen2.gguf"

"$BIN" --selftest > "$WORK/selftest.txt"
rg -q '^device_count=1$' "$WORK/selftest.txt"
rg -q 'type=CPU' "$WORK/selftest.txt"
rg -q '^gpu_offload_supported=false$' "$WORK/selftest.txt"

"$BIN" --model "$WORK/tiny-qwen2.gguf" --tokens 5,7 --threads 1 \
    --logits "$WORK/tiny-logits.f32le" --receipt "$WORK/tiny-receipt.json" \
    > "$WORK/tiny-run.stdout"

python3 - "$WORK" <<'PY'
import json, math, pathlib, struct, sys

work = pathlib.Path(sys.argv[1])
receipt = json.loads((work / "tiny-receipt.json").read_text())
n_vocab = receipt["n_vocab"]
data = (work / "tiny-logits.f32le").read_bytes()
assert len(data) == receipt["logits_bytes"] == len(receipt["tokens"]) * n_vocab * 4
for index, position in enumerate(receipt["positions"]):
    row = struct.unpack_from("<%df" % n_vocab, data, index * n_vocab * 4)
    best, best_value = -1, -math.inf
    for token, value in enumerate(row):
        if value > best_value:
            best, best_value = token, value
    assert best == position["greedy"], (best, position)
    assert abs(best_value - position["max"]) < 1e-6, (best_value, position["max"])
    assert all(math.isfinite(value) for value in row)
print("smoke: receipt, f32le layout and greedy IDs agree with an independent argmax")
PY

echo "smoke: ok ($WORK)"
