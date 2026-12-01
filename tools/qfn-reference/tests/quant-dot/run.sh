#!/bin/sh
# Build, run and export the quantized matvec fixture.
#
#   LLAMA_DIR=<pinned llama.cpp tree> BUILD_DIR=<private build dir> [VECTORS_DIR=<new dir>] \
#     tools/qfn-reference/tests/quant-dot/run.sh
#
# Writes $BUILD_DIR/quant-dot-results.json (baseline, unchanged schema) and a golden vector bundle
# in $VECTORS_DIR (default $BUILD_DIR/quant-dot-vectors), then verifies the pin, counts, finiteness
# and every slice hash. Exit: 0 ok, 2 control failure, 3 setup/IO/pin/validation failure.
set -eu

: "${LLAMA_DIR:?set LLAMA_DIR to the pinned llama.cpp tree}"
: "${BUILD_DIR:?set BUILD_DIR to a private build directory}"
COMMIT=${COMMIT:-918fe468dbaae80bcdaf975c1b368023f2578ead}
VECTORS_DIR=${VECTORS_DIR:-$BUILD_DIR/quant-dot-vectors}
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

cmake -S "$HERE" -B "$BUILD_DIR" \
    -DLLAMA_DIR="$LLAMA_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPINNED_COMMIT="$COMMIT" > "$BUILD_DIR.configure.log" 2>&1 || {
        cat "$BUILD_DIR.configure.log" >&2; exit 3;
    }
cmake --build "$BUILD_DIR" --target quant-dot -j "${JOBS:-8}"

"$BUILD_DIR/quant-dot" \
    --out "$BUILD_DIR/quant-dot-results.json" \
    --export "$VECTORS_DIR" \
    --expect-commit "$COMMIT"

python3 - "$VECTORS_DIR" "$COMMIT" <<'PY'
import hashlib, json, math, pathlib, sys

root = pathlib.Path(sys.argv[1])
commit = sys.argv[2]
manifest = json.loads((root / "manifest.json").read_text())
blob = (root / "vectors.bin").read_bytes()

assert manifest["format"] == "qfn-quant-dot-vectors/1", manifest["format"]
assert manifest["pin"]["commit"] == commit, manifest["pin"]
assert manifest["pin"]["qwen4exp_sha256"] == "5f51da1271186b4f1fe2480efc5b5ebc2d13b51786123debc57bf8d17e6745ab"
assert manifest["pin"]["ggml_cpu_sha256"] == "1633dd82913523668f3ff5db7880d630d56944e20f6c2a41a7b4fe90673eb6cf"
assert hashlib.sha256(blob).hexdigest() == manifest["vectors"]["sha256"]
assert manifest["counts"]["vectors"] == 50, manifest["counts"]
assert manifest["counts"]["witnesses"] >= 1
assert manifest["counts"]["types"] == 10

def sha(data):
    return hashlib.sha256(data).hexdigest()

vectors = 0
for t in manifest["types"]:
    for c in t["cases"]:
        for key in ("weights", "act", "act_q"):
            part = c[key]
            data = blob[part["offset"]:part["offset"] + part["len"]]
            assert len(data) == part["len"], (t["type"], c["case"], key)
            assert sha(data) == part["sha256"], (t["type"], c["case"], key)
        for key in ("expected_upstream", "expected_dot_f32_f64", "expected_dot_f32_f32acc",
                    "expected_dot_deq_f64", "act_max_err"):
            assert math.isfinite(c[key]), (t["type"], c["case"], key)
        if c["zero_scale"]:
            assert c["expected_upstream"] == 0.0
            assert c["expected_dot_f32_f64"] == 0.0
            assert c["expected_dot_deq_f64"] == 0.0
        vectors += 1
assert vectors == 50, vectors
print(f"bundle_ok vectors={vectors} witnesses={manifest['counts']['witnesses']} "
      f"vectors_bin={manifest['vectors']['sha256']}")
PY

printf 'manifest_sha256='
sha256sum "$VECTORS_DIR/manifest.json" 2>/dev/null || shasum -a 256 "$VECTORS_DIR/manifest.json"
printf 'baseline_results_sha256='
sha256sum "$BUILD_DIR/quant-dot-results.json" 2>/dev/null || shasum -a 256 "$BUILD_DIR/quant-dot-results.json"
echo "vectors_dir=$VECTORS_DIR"
