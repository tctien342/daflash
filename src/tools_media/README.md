# Client tool frames and private mini-tool execution

`ToolCallFrame` assembles one QFN client tool call for Chat Completions ([API-01](../../modules/protocols/README.md)). Serving opens and closes the frame only on the pinned tool marker IDs after the CPU step succeeds. The parser holds at most 8 KiB, validates UTF-8 and checks the completed frame against the advertised definitions. It never executes the call, and ordinary tokens that spell a frame marker do not open a frame.

## Private mini-tools

`MiniBatchFrame` shares the bounded UTF-8 collector and QFN frame scanner with the client route. It checks the whole `engine_mini_batch` envelope before execution, rejects repeated object keys and item IDs, and supplies canonical JSON argument bytes for the durable digest.

`MiniBatchRunner` creates an exclusive session file under an engine-issued scope and runs the validated batch with only calculator, datetime and regex enabled. Its caller checks live slot ownership before and between items and after the durable write. That caller alone renders and injects the resulting JSON as private continuation input. This module does not send deltas or parse ordinary output text.

## Frame provenance fixtures

A single request owner holds the fixture-only `Journal`. `apply` accepts already classified `PrivateFrame`s addressed by `CallKey` (epoch and call ID). The upstream slot and grammar must establish provenance and classify private markers separately from public text and client tool calls. The journal does not scan text for markers or verify slot commitment itself. Rejected and speculative frames, and frames from any noncurrent epoch, cannot change its state. `advance_epoch` retires the old scope; it is not recovery or replay across generations.

- `Begin` opens a pending entry. `Arguments` appends up to 4,096 bytes in total, validating UTF-8 incrementally and checking the opening JSON object delimiter. Only an explicit committed `Finish` validates the entire JSON object with `serde_json` and records its exact-byte SHA-256 using `sha2`. Argument bytes are dropped at completion or terminal rejection; no payload is persisted or emitted.
- Invalid, ambiguous (second `Begin`) and cancelled calls cannot be reopened under the same key. Authoritative `Cancel` can retire even an ID whose `Begin` has not yet arrived. The eight-entry limit includes terminal entries; exhaustion does not evict earlier receipts or tombstones.
- A completed record is immutable. Repeated `Finish` is a no-op. `receipt` returns only a fixed `FixtureResult::Accepted` once the record has been stored, never the arguments, digest or parser diagnostics. This is a grammar/framing receipt, not a tool result calculated from the arguments.

`ExecutionJournal::run_batch` takes an already classified private batch with up to eight calls. Calls carry a logical ID, a registry name and bounded JSON object arguments. The batch returns ordered, item-local outcomes; duplicate IDs do not run. A calculator expression can read `$<id>` from an earlier successful numeric item in the batch. For example, `comb(20,3)` yields `1140` and `$1/4` yields `285` if the first item has ID `1`.

The registry includes calculator, datetime, regex and capability-gated scratchpad, request settings and runtime status helpers. Datetime reads TZif from `/usr/share/zoneinfo` and uses the supplied Unix time. Regex caps input and compiled size, and checks the deadline before and after bounded compile and match steps. The scratchpad is versioned per session, temperature is request-local, effort changes record the supplied commit boundary, and runtime status is an unavailable stub.

The execution journal reserves a call before running it and stores its outcome before returning it. Replays in later generations check the tool and exact argument digest and reuse the stored outcome, including the original datetime, setting boundary and exact numeric value. A journal built with `new` keeps that record in memory for as long as its owner; `open` adds the durable record below.

## Durable record

`ExecutionJournal::open` takes a directory the caller owns, creates nothing above it and uses one file per session (`session-<hex>.journal`, mode 0600). The writer holds that file's exclusive lock for as long as it lives, so a second owner of the same session is refused rather than interleaved. Every entry names its session, request and call ID, so a later request of the same session validates the whole file and then keeps only its own records.

A bounded frame contains a format marker, a checked payload length, the payload and its SHA-256. Opening scans the frames, truncates a torn final frame if present, then syncs the retained file and its directory before replay. A damaged frame is refused rather than discarded. A reservation can complete or become uncertain; either outcome can be linked to later generations. Replay refuses invalid transitions, entries for another session, duplicate links and generation regressions.

The order is the contract. A reservation is synced before the effect may run, and a completion is synced before the result is visible or answers a later item. A replay appends its link only for a generation that has not reused that record yet, and a durable call that stays uncertain records the reuse the same way. Opening makes every retained reservation uncertain, durably, before the ID may be reused or refused: its effect may already have run, so it is never retried automatically. Any append error fences the handle: it ends the batch, publishes nothing and answers no replay until the session is opened again, because the retained tail is no longer known. An outcome keeps its exact typed value: a number as the calculator's canonical form and a temperature as its exact bits.

Settings and scratchpad contents stay in memory; only the outcomes that refer to them are recorded. The retained file is the whole record: entries are neither compacted nor deleted, so a session's history grows with its replays.

Run `cargo test --offline --locked --lib tools_media::` for frame and journal tests and `cargo test --offline --locked --lib wire::chat` for the client tool binding. Run `cargo test --offline --locked --lib serving::tests` for private continuation and accounting fixtures. Media encoding and journal compaction are outside this slice.
