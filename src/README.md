# Engine source

The root crate is the DaFlash execution path; `sim/` is an independent scheduler fixture. `manifest.rs` defines decoded metadata, absolute half-open tensor ranges within one shard and per-row GGML layout arithmetic. Model code must use the tensor dtype rather than the pack name. Only a loader check against the actual mapped length establishes that a range can be used. A manifest is not a readiness capability.

The `inspect` command in `main.rs` opens a `pack::QfnPack` using the four fixed identities in `assets.rs`. It preflights the aggregate snapshot budget and file sizes, obtains loader leases, validates splits and the semantic model manifest, then passes native PLE bytes to the scalar kernel. No partially validated pack is returned. The command prints a digest of little-endian f32 values and explicitly reports `text_ready=false`.

For `eval`, `eval.rs` consumes explicit token IDs in order using `cpu::QfnCpu` and can write an exclusive-create file of final f32le logits. For `serve`, `serving.rs` holds the immutable pack/tokenizer and owns the bounded CPU pool. It checks the operator context limit before admission. Each admitted job runs the ordered target graph and sends only committed, phase-tagged deltas to the wire. UTF-8 fragments spanning BPE tokens are carried until delivery. The slice does not provide checkpointing, speculation, continuous batching or extended RoPE.

Run the CPU suite from the project root with `cargo test --offline --locked`.
