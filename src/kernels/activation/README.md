# Prepared projection input: validation tools

The implementation is [`../activation.rs`](../activation.rs); the [kernel contract and reproduction commands](../README.md#opt-in-projection-activations-ker-01-ker-04-dev-02) describe its supported dtypes, error handling and numerical scope. `tests.rs` exercises the Rust API with synthetic blocks; [the replay test](tests/README.md) checks the same entry points against recorded native GGML output. These fixtures do not change graph dispatch.

`replay.py` validates a local pinned bundle and historical results, writes a temporary case index, and runs exactly the ignored Rust replay test. `oracle_witness.cpp` links to an existing local CPU GGML build and checks an ISA-sensitive rounding case. Neither tool needs the original model or accesses the guest.
