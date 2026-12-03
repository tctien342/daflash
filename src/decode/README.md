# Internal speculative verifier

**Contracts:** [decode](../../modules/decode/README.md) (DEC-01 to DEC-06). This page describes the implementation; the contracts above are the specification.

**Contracts:** DEC-02 (target-row consumer), DEC-03, DEC-05 (candidate isolation), PRO-04 (window boundary).

[`verify_greedy`](mod.rs) and [`verify_sampled`](mod.rs) take read-only rows in vocabulary order. Row `i` is the target decision **before** consuming proposed token `i`, conditional on the preceding draft IDs. The bonus row is conditional on the entire draft. The caller must align each row with the correct prefix, model, sampler, grammar and phase. This module does not run the model, prepare batches, or verify row provenance.

- Greedy takes finite `f32` logits with an optional eligibility mask. It chooses the lowest allowed ID at an equal maximum, without softmax. No allowed ID is an error.
- Sampled takes two full `f64` mass vectors *after* sampling controls and masks (and the draft prior, if any). They must be finite and nonnegative, with finite nonzero totals and representable normalized support. Each distribution is normalized on its own. A proposed ID must have nonzero draft mass. Independent injected uniforms in `[0, 1)` choose acceptance and, on rejection, the normalized positive residual over **all** IDs (including IDs outside draft support). Equality at either cutoff advances to the rejection or next positive bucket, respectively. The bonus uses the post-mask target distribution alone. The verifier does not implement a sampler policy or advance an RNG.
- The minimum remaining context, output, token credit, and same-phase span bounds all selected tokens. Overlong input is an error, even if an early token would have stopped the window. After the first mismatch, return the preceding accepted prefix and one target correction. If all proposals pass and room remains, require the target bonus row. A zero-depth window with room can take its only token from the target row. With no room there is no bonus and no row is read.
- Any selected EOS or supplied phase-boundary token ends verification, whether accepted, corrected, or selected as a bonus. The terminal ID is part of the candidate, not a usage award. QFN's closing thinking token is a phase boundary for which the caller must materialize the token under the answering profile; the verifier does not choose K. EOS takes priority if the IDs overlap. Shape, token, mass and draw errors on reached inputs return no candidate. Rejected or terminal suffix rows and unreachable bonus rows are not inspected.

The result is a count into the borrowed proposal list and at most one correction or bonus ID, with an optional stop reason. It does not contain a slot owner, generation or authorization to publish. The slot must still validate those and coordinate state, RNG, grammar, phase, credit, tool events and publication at the actual commit frontier. No draft weight loading, cache/slot API change, or new dependencies are needed.

## Acceptance

Run `CARGO_BUILD_JOBS=1 cargo test --offline --locked --lib decode::tests::`. The suite checks first-max and masking, independent upper bounds, malformed reached rows and uniforms, acceptance and residual cutoffs, and stop tokens on all three selection paths. The exact mass oracle enumerates 1,152 proposal/acceptance/residual combinations against a separate target ticket bag. The [reduced graph adapter](tests/cpu.rs) feeds real QFN CPU rows into greedy verification and compares with sequential target-only decisions without producing client output. It uses the existing synthetic mapped weights and cannot establish original-pack parity.

Only the library test target registers `decode`; the decision implementation is an internal candidate, not live decoding. Ragged execution, backend placement and performance, runtime speculation, and atomic slot integration and rollback remain separate gates.
