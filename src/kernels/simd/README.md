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

Run `cargo test --offline --locked --lib kernels::` for shape, feature, tail and
scalar-parity checks. The ignored real-row and timing tests require the logged
original-pack operand fixtures; test against the unchanged scalar dot and the
pinned oracle before drawing conclusions from throughput.
