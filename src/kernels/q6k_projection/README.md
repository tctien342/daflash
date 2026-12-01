# Packed Q6_K scalar projection

This internal candidate exercises [KER-01 and KER-04](../../../modules/kernels/README.md) and the scalar-kernel portion of [DEV-02](../../../modules/backends/README.md). It has no production caller. The isolated test registers it as a private child of `kernels::activation` so it can borrow the existing Q8_K representation without adding a public accessor. It does not replace `PreparedInput::dot_row`, the ordinary graph, or the embedding gather.

`Q6KProjection::new` borrows contiguous GGML rows and the tensor name. The caller supplies the actual dtype, width and row count. Width must be a nonzero multiple of 256 and the matrix must contain exactly `rows * (width / 256) * 210` bytes. There is no row padding or alignment requirement. `prepare` calls the existing Q8_K converter and retains its typed error as a source. `project` accepts the resulting `PreparedInput`, reused across rows or other candidate matrices of the same width. It borrows both operands and reserves one f32 result per row. Geometry, input compatibility, workspace and non-finite results can fail; error messages identify the tensor and, where applicable, the lane or zero-based row and block. No partial result leaves the function.

Each Q6_K block has 128 low-nibble bytes, 64 high-pair bytes, 16 signed group scales and a little-endian binary16 scale. The corresponding prepared Q8_K block has a little-endian f32 scale, 256 signed byte lanes and 16 little-endian i16 group sums. The kernel forms `Σ(code6 * q8) - 32 * bsum` for each 16-lane group, multiplies by the signed group scale, and accumulates in `i32`. It scales each integer block result by the two block scales and adds it in row/block order in f32. This follows the packed format at GGML pin `918fe468dbaae80bcdaf975c1b368023f2578ead`, without promising identical SIMD reduction or rounding. No weight row is materialized as floats.

## Focused tests

```sh
# Use a private CARGO_TARGET_DIR and TMPDIR.
export CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
cargo test --offline --locked --lib q6k_projection
# The retained path is read-only. Do not regenerate the export to run this test.
DAFLASH_QDOT_ROOT=/tmp/daflash-oracle-t37g cargo test --offline --locked --lib \
  kernels::activation::q6k_projection::tests::replay::replay_retained_q6k_vectors \
  -- --exact --ignored --nocapture
cargo clippy --offline --locked --lib --tests -- -D warnings
rustfmt --check --edition 2024 --style-edition 2024 src/kernels/activation.rs
```

The ordinary tests cover unaligned, nonuniform multi-row and multi-block projections, signed extrema, zero weight scales and activation blocks, invalid dtypes, partial blocks, extent overflow, short/trailing bytes, and tensor context on activation and arithmetic failures. The independent oracle scatters the packed byte streams into float lanes and dots in f64 without using the group sums.

The replay authenticates the three retained artifacts documented in the [quant-dot receipt](../../../docs/evidence/quant-dot-arm64/README.md), then checks the selected weight, input and activation slice digests. For each of the five Q6_K cases, row zero is the retained weight row and row one reorders those three blocks, sharing the same prepared input. It compares the prepared bytes and first row to the retained native conversion and dot, checks that the independent decode reproduces the retained C f64 dot, and checks both Rust rows against that independent decoder. The native dot's absolute fixture limit is `2e-5`; the oracle check uses a magnitude-scaled floating-point bound for the normal-range test operands. The separate retained Q8_0 converter witnesses do not apply to this Q8_K path.

These are synthetic fixture checks. They neither enable runtime dispatch nor qualify other ISAs, original-pack parity, or full-graph G1.
