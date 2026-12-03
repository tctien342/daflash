# Prepared CPU projection leaves

KER-04. On Linux x86-64 the registry intersects Rust's runtime ISA detection
(including OS vector state) with the flags common to the online CPUs reported
by Linux. Prepared inputs can move between pool workers, so a missing or mixed
feature report cannot authorize a leaf that needs that feature. Restart the
process after a change to the host or guest ISA/topology. Other targets use the
portable prepared dot.

`prepare_projection_input` binds the selected leaf to the stored weight dtype
and keeps that choice when the input becomes owned. `PreparedInput::dot_row`
checks the complete weight extent before calling a leaf. The operand is the
same prepared activation that the portable dot consumes. Leaves do not allocate,
requantize or publish state. Raw dot and row decode do not use this registry.

IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, Q2_0, Q5_0 and BF16 use AVX2. F32, Q6_K and
Q8_0 additionally require FMA to preserve the pinned accumulation. These leaves do not require
F16C. Feature masking in tests can only remove detected capabilities.

`Packed::mv_expert_plane` opts routed CPU projections into separate grouped
integer leaves for IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, Q2_0 and Q5_0. The stored
rows and Q8 activation encoder are unchanged. The grouped dot can round
f32 results differently from the ordinary row-order dot. IQ2_S requires FMA
as well as AVX2 for its block accumulation; unsupported ISA or dtype keeps
the ordinary path. The BMI2/F16C tier expands the four packed grid indices
and decodes the block scale faster; it keeps the same FMA lane tree.

Hybrid miss waves on one pool share the prepared gate/up input and submit one
batch of worker jobs. Workers take ready row tiles; the last gate/up tile for
each rank prepares that rank's down input. The caller publishes only missing
slots after the batch joins, without changing rank order. Incompatible homes
retain the existing home-aware path. A lone routed miss uses the existing row
tasks. For Q2_0 on AVX2/F16C, a wave also derives transposed quants, signed
sums and decoded scales once from each rank's canonical Q8_0 input. Each row
still rounds and accumulates the two halves of each block in V5 order.

Run `cargo test --offline --locked --lib kernels::` for shape, feature, tail and
scalar-parity checks. The ignored real-row and timing tests require the logged
original-pack operand fixtures; test against the unchanged scalar dot and the
pinned oracle before drawing conclusions from throughput.

Set `DAFLASH_OPCOVERAGE_ROOT` for the IQ2_S fixture and `DAFLASH_Q6K_CASES`
for the Q6_K fixture before running their ignored tests. Set each to the
directory containing its captured operands, for example
`<archive>/dev02-opcoverage`. Neither variable has a default.
