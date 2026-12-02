# CPU GDN recurrence

`GdnState::prepare_on` computes convolution history, normalized q/k rows, a
successor delta-rule matrix, and the gated readout without modifying the
committed state. The graph publishes the successor only when the whole token
succeeds. Device-owned eval layers do not use this path.

`parallel.rs` runs disjoint convolution channels and independent value heads
on the existing CPU pool. Each job owns its buffers, never dispatches nested
work, and returns its results to the caller. The convolution joins before q/k/v
is consumed. The caller gathers head tiles in bounded waves and scatters back
into canonical `(i, head, j)` order. The checkpoint format is unchanged.

Owned float payloads are capped at 1 MiB for convolution and 2 MiB per delta
wave, excluding the canonical successor/readout and ordinary graph buffers.
Job/allocator metadata is not part of these payload limits. Small or oversized
geometry keeps the serial path. An allocation or join error returns no partial
successor. Normal input, output and state finiteness checks still apply.

`simd.rs` processes independent columns of one delta tile with AVX2, after the
common host ISA check. The contracted axis ascends exactly as in the scalar
path; multiplication and addition stay separate. The scalar fallback is also
the differential oracle. Run `cargo test --offline --locked --lib cpu::gdn`
for shape, tail, order, and pooled successor checks.
