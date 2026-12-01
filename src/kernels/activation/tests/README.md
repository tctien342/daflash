# Synthetic GGML replay test

`replay.rs` is an ignored, test-only module. Use [the Python driver](../replay.py), which verifies the pinned input hashes and supplies a temporary case index plus the synthetic packed blob. The test checks original and prepared Rust dot products on the same weight bytes, compares each prepared activation to the recorded native conversion, and reports observed absolute differences. It does not mutate inputs or treat a Mac result as a Broadwell execution. See the [kernel test commands and limits](../../README.md#local-synthetic-differential).
