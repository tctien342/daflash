#!/bin/sh
# Docker route for the x86_64 CPU-only reference. Requires a running Docker/Podman daemon.
#
#   LLAMA_DIR=<pinned tree> BUILD_DIR=<private dir> tools/qfn-reference/build-x86-docker.sh
#
# The script assembles a private build context (no writes outside BUILD_DIR), builds the image with
# --platform linux/amd64, runs `--selftest` inside the image and copies the binary out.
#
# Not executed for the current handoff: the local daemon was unavailable. build-x86-linux.sh is the
# executed, no-daemon path.
set -eu

: "${LLAMA_DIR:?set LLAMA_DIR to the pinned llama.cpp tree}"
: "${BUILD_DIR:?set BUILD_DIR to a private build directory}"
: "${DOCKER:=docker}"

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CONTEXT="$BUILD_DIR/docker-context"
OUT="$BUILD_DIR/docker"
TAG=${TAG:-daflash-qfn-x86:local}

rm -rf "$CONTEXT" "$OUT"
mkdir -p "$CONTEXT" "$OUT"
cp -R "$LLAMA_DIR" "$CONTEXT/llama.cpp"
mkdir -p "$CONTEXT/runner"
cp "$HERE/CMakeLists.txt" "$HERE/qfn_logits.cpp" "$CONTEXT/runner/"

"$DOCKER" build --platform linux/amd64 -t "$TAG" -f "$HERE/Dockerfile.x86" "$CONTEXT"
cid=$("$DOCKER" create --platform linux/amd64 "$TAG")
trap '$DOCKER rm -f "$cid" >/dev/null 2>&1 || true' EXIT
"$DOCKER" cp "$cid:/work/qfn-logits" "$OUT/qfn-logits"
"$DOCKER" run --rm --platform linux/amd64 "$TAG"
file "$OUT/qfn-logits"
sha256sum "$OUT/qfn-logits" 2>/dev/null || shasum -a 256 "$OUT/qfn-logits"
