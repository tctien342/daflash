# CPU layer slices

DEV-02 / KER-02, test ladder T2. Use a CPU-only eval of the frozen model and explicit token IDs. Capture writes the boundary activations and state transitions for all positions. It does not change the serving executor or create a checkpoint that a request can restore.

```sh
daflash eval "$PACK" --weight-budget-gib 88 --mmap-weights --trust-weights \
  --cpu-threads 8 --tokens "$FROZEN_IDS" --capture-slices "$NEW_DIR"
daflash slice "$NEW_DIR" --layers gdn:0,qsa:3,moe:8 \
  --positions 7..9 --repeat 1 --trust-weights
```

`--trust-weights` has the same immutable-file promise as eval. Without it, `slice` authenticates the mapped shards. Put complete captures under `<archive>/slices/`, keyed by the SHA-256 of the ordered pinned shard digests and the producer's source commit. Build a clean producer revision and retain its binary digest with the evidence. Trusted mmap is not a new authentication of the weight bytes. The manifest appears only after all declared positions have committed and the archive writer finishes. A failed run may leave partial data, but it cannot be opened for replay. See `archive.rs` for the indexed f32le layout.

Select a complete layer by number, all sites of a kind by name, or a single site as `kind:id`. Valid kinds are `gdn`, `qsa`, `moe`, `hc-attn`, `hc-ffn`, `ple`, and `head` (`ple` and `head` have no ID). Positions are zero-based and half-open. Numeric layer input is the HC residual *after* any separate PLE step. Replays of separate sites read their own recorded inputs; choosing several sites does not run the rest of the model. GDN uses the prior recorded successor at a nonzero first position; QSA and PLE reconstruct the prefix from recorded append/update rows. Inside a selected range, each step uses the state actually produced by the preceding replay step.

The compared values per position include the layer or operator output and, where applicable, state: GDN matrix and convolution history, QSA K/V/indexer append and any completed pooled key, and PLE update. Same-thread-count replays require matching f32 bits. With a different count, each compared tensor must have relative L2 error at most `1e-5`. `compute_s` excludes archive I/O, comparison, binding and prefix reconstruction. `wall_s` includes replay setup and validation but not pack open. `estimated_selected_tok_s` is positions divided by summed selected-site compute, not serving throughput. Do not sum overlapping or duplicate selectors to infer whole-model speed.

T0: `cargo test --offline --locked --lib cpu::slices` and `cargo test --offline --locked --bin daflash slice_cli`. T2: use a validated capture and replay only the sites affected by a change. T3: whole model on the first 16 frozen IDs before handing off a candidate. T4 is the integration gate, not a local edit check.
