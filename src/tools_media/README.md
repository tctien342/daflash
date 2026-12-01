# Private call assembly and journal

This internal M5 candidate covers bounded private frame assembly and in-memory fixture receipts ([AUX-01/04](../../modules/tools-media/README.md)), plus the journal side of commit isolation ([DEC-05](../../modules/decode/README.md), [SLT-03](../../modules/slots/README.md)). It is linked only by the library test target. It is not a public event or a serving capability.

A single request owner holds `Journal`. `apply` accepts already classified `PrivateFrame`s addressed by `CallKey` (epoch and call ID). The upstream slot and grammar must establish provenance and classify private markers separately from public text and client tool calls. The journal does not scan text for markers or verify slot commitment itself. Rejected and speculative frames, and frames from any noncurrent epoch, cannot change its state. `advance_epoch` retires the old scope; it is not recovery or replay across generations.

- `Begin` opens a pending entry. `Arguments` appends up to 4,096 bytes in total, validating UTF-8 incrementally and checking the opening JSON object delimiter. Only an explicit committed `Finish` validates the entire JSON object with `serde_json` and records its exact-byte SHA-256 using `sha2`. Argument bytes are dropped at completion or terminal rejection; no payload is persisted or emitted.
- Invalid, ambiguous (second `Begin`) and cancelled calls cannot be reopened under the same key. Authoritative `Cancel` can retire even an ID whose `Begin` has not yet arrived. The eight-entry limit includes terminal entries; exhaustion does not evict earlier receipts or tombstones.
- A completed record is immutable. Repeated `Finish` is a no-op. `receipt` returns only a fixed `FixtureResult::Accepted` once the record has been stored, never the arguments, digest or parser diagnostics. This is a grammar/framing receipt, not a tool result calculated from the arguments.

Tool registry, batch semantics, calculator (AUX-02), helpers (AUX-03), real tool execution, media encoding (AUX-05), durable recovery and template continuation are unimplemented. There is no dispatch, disk I/O, network I/O or provider serializer change. Verified slot/grammar wiring and an end-to-end provider privacy check remain separate integration gates.

Run `CARGO_BUILD_JOBS=1 cargo test --offline --locked --lib tools_media::tests::`. The synthetic fixtures cover split UTF-8, a rejected prefix, speculative input, reuse of the same ID at a higher epoch, completion replay, malformed or partial JSON, cancellation and the byte/entry limits.
