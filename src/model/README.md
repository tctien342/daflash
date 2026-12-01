# QFN inspection schema

`validate` takes the loader's checked indexes in split order. It scans the union of tensor descriptors and checks the first index's Qwen4Exp configuration and tokenizer metadata. `QfnSchema` identifies the native PLE tensor and its index in the supplied slice; the loader still owns the backing bytes.

`config.rs` checks model topology and Engram metadata. `tensors.rs` describes the pinned revision's exact GGML tensor names, dimensions and types. `tokenizer.rs` checks tokenizer and template descriptors. Inspection does not read or copy payloads, verify shard digests, publish a generation or make text ready. Diagnostics identify the failing tensor or metadata key.

`bpe.rs` builds an immutable raw tokenizer from metadata. `chat.rs` implements the default pinned template for a single text turn and checks its SHA-256 before use. `output.rs` classifies generated IDs before decoding so stop/thinking markers and unsupported IDs do not become visible text. No file opens or mutations occur during encoding, rendering or decoding.

See [MOD-01 and MOD-02](../../modules/models/README.md). Run `cargo test --offline --locked --lib model` from the crate root.
