# Integration tests

`pack.rs` exercises loader snapshots, model-facing split indexes and scalar kernel consumption in the same CPU process. It uses generated GGUF bytes, not substituted model weights. The test cannot qualify QFN inference. Run `cargo test --offline --locked --test pack`; use the pinned-pack inspector separately on the authorized asset host.
