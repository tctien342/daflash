#!/bin/sh
# Cross-build qfn-logits for x86_64 Linux with a private Zig toolchain.
#
# Why: the G1 reference must run on the x86 evidence host, but this Mac is arm64. Docker
# (`--platform linux/amd64`) is the preferred path when a daemon is available; this script covers
# the no-daemon case with a genuine cross toolchain that lives only under BUILD_DIR.
#
# Requirements:
#   ZIG        path to a Zig binary (0.14.x tested)
#   LLAMA_DIR  pinned llama.cpp tree (commit 918fe468...)
#   BUILD_DIR  private scratch/build directory (nothing is written outside it)
#
# Output: $BUILD_DIR/qfn-logits — static x86_64 Linux ELF, baseline AVX2/FMA/F16C/BMI2
# (Broadwell and later). It CANNOT run on this arm64 host; the native build is separate.
#
# Record in the receipt: Zig version, LLAMA_DIR commit/tarball digest, the exact cmake line below,
# `file` output and the binary sha256.

set -eu

: "${ZIG:?set ZIG to the zig binary}"
: "${LLAMA_DIR:?set LLAMA_DIR to the pinned llama.cpp tree}"
: "${BUILD_DIR:?set BUILD_DIR to a private build directory}"

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

mkdir -p "$BUILD_DIR/bin" "$BUILD_DIR/build"
ZIG_ABS=$(CDPATH= cd -- "$(dirname -- "$ZIG")" && pwd)/$(basename "$ZIG")

cat > "$BUILD_DIR/bin/zigcc" <<EOF
#!/bin/sh
exec "$ZIG_ABS" cc -target x86_64-linux-musl "\$@"
EOF
cat > "$BUILD_DIR/bin/zigcxx" <<EOF
#!/bin/sh
exec "$ZIG_ABS" c++ -target x86_64-linux-musl "\$@"
EOF
cat > "$BUILD_DIR/bin/zigar" <<EOF
#!/bin/sh
exec "$ZIG_ABS" ar "\$@"
EOF
cat > "$BUILD_DIR/bin/zigranlib" <<EOF
#!/bin/sh
exec "$ZIG_ABS" ranlib "\$@"
EOF
chmod +x "$BUILD_DIR"/bin/zig*

cat > "$BUILD_DIR/toolchain.cmake" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_C_COMPILER   "$BUILD_DIR/bin/zigcc")
set(CMAKE_CXX_COMPILER "$BUILD_DIR/bin/zigcxx")
set(CMAKE_AR           "$BUILD_DIR/bin/zigar")
set(CMAKE_RANLIB       "$BUILD_DIR/bin/zigranlib")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
EOF

cmake -S "$HERE" -B "$BUILD_DIR/build" \
    -DLLAMA_DIR="$LLAMA_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$BUILD_DIR/toolchain.cmake" \
    -DGGML_NATIVE=OFF \
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
    -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF \
    -DGGML_AVX_VNNI=OFF

cmake --build "$BUILD_DIR/build" --target qfn-logits -j "${JOBS:-8}"

cp "$BUILD_DIR/build/qfn-logits" "$BUILD_DIR/qfn-logits"
printf '\nzig:        %s\n' "$("$ZIG_ABS" version)"
printf 'llama dir:  %s\n' "$LLAMA_DIR"
printf 'binary:     %s\n' "$BUILD_DIR/qfn-logits"
file "$BUILD_DIR/qfn-logits"
sha256sum "$BUILD_DIR/qfn-logits" 2>/dev/null || shasum -a 256 "$BUILD_DIR/qfn-logits"
