# Reduced CPU tokens over loopback HTTP

**Contracts:** API-01, API-04, SCH-05, SLT-03. This Mac fixture checks whether the HTTP route publishes the tokens the CPU actually materialized. It does not establish original-pack numerical parity or qualify a physical server.

The [output and quota tests](../../../src/serving/cpu_wire_tests.rs) send real `POST /v1/chat/completions` requests to an in-process ephemeral loopback listener. A fixture adapter encodes one user message with three ordinary mapped byte tokens, checks the context policy, reserves logical state and binds a verified reduced GGUF under a slot grant. From that point, it calls the same [generation loop](../../../src/serving.rs) as the CPU route: prefill, greedy decision, charged CPU step, typed delta, slot and response writer. A separate mapped instance of the same target runs the prompt uninterrupted and selects each unique maximum independently; its one-to-one ID/byte map checks what arrived on the socket. This control is independent of serving, **not** an independent implementation of model arithmetic.

| Case | Streaming | Buffered |
|---|---|---|
| 33 prompt IDs (32+1), two generated IDs | Role, `B`, `C` as reasoning deltas, `length`, usage 33 prompt / 2 completion / 35 total (0 cached), one `[DONE]`, EOF | HTTP 200; empty content, reasoning `BC`, same finish and usage, EOF |
| 7,180-byte cap; materializing the second ID would require 7,204 | Role and already committed `B`, then `generation_failed` and EOF. No `C`, finish, usage record or `[DONE]` | HTTP 500 with only the error object, EOF |

The control selected IDs `[1, 2]`. Logical state returned to zero in all four requests. The owner also tested two disposable mutations: dropping the final prompt ID changed the first output, and publishing before the CPU step exposed the denied second ID. The assertions failed in both cases; neither mutation is in the integrated source.

Run `cargo test --offline --locked --lib serving::cpu_wire_tests -- --nocapture`. At the initial main-checkout pickup (Darwin arm64), 2 focused tests passed; 129 library + 2 CLI + 2 integration passed overall, 3 ignored. Format, all-target Clippy with warnings denied and a Linux-musl release cross-build passed. Main logs: `/local/private-path`, three-file SHA-256 manifest `e6bcecfde10c44319a61c0e6d41a0f8b7ada8164c36cf4399e2272c4855df689`.

## Linux loopback replay

Runtime and Public accepted the two reduced cases above on Linux at checkpoint `2e367c353a3a11fde77a5e3c1b5f528c02f5fbfe`. `cargo test --offline --locked --lib serving::cpu_wire_tests:: -- --nocapture` exited 0: 2 passed, 239 filtered. The real HTTP server and post-bind CPU/slot/commit path returned IDs `[1, 2]`, reasoning `BC` and usage 33/2/35. The 7,180-byte cap denied growth to 7,204 bytes; there was no second delta or successful terminal, and the charge returned to zero. See the run log (private development receipt).

The fixture substitutes normal startup, tokenizer/render and pack/canary; it neither establishes Linux FIN/reuse nor qualifies original-pack Chat. The FIN and four-slot results below remain Mac evidence.

## FIN and reuse of a single slot

The [Mac FIN test](../../../src/serving/cpu_wire_tests/fin.rs) extends the two quota cases above. After receiving only the assistant role, the client half-closed its write side. Its existing buffered reader reached EOF with no extra byte **before** the fixture let the granted prefill step run. The old CPU then committed position 31 → 32 privately, in the same detached grant. Its logical charge grew from 7,124 to 7,148 bytes.

A different valid POST got a pre-admission HTTP 429 `slot_full`. The budget was 13,712 bytes: enough for both the old charge and the new 6,564-byte precharge, so the rejection was a slot limit, not a byte limit. The charge stayed at 7,148 until the grant was released. The old epoch retired with exactly 33 grants (one bind, 32 prompt steps), no decode and zero outstanding bytes. A single new submission on the **same** listener, engine and pool returned HTTP 200, a fresh request ID, reasoning `BC`, usage 33/2/35, `[DONE]` and EOF. It did not retry.

Main receipt: `/local/private-path`, six-file manifest `eeaa8933cc657f2b235760530bd44798c73fbebcf51137d1a6050fd5e1c7734e`. The exact FIN test, all three CPU-to-wire tests and four prefill tests passed. Full suite: 130 library + 2 CLI + 2 integration passed; 3 ignored. Format, Clippy and Linux-musl release cross-build passed. The read-only grant observer is test-only; FIN prevents future grants, not the completion of a CPU kernel already in progress.

## Four live requests on one budget

The [four-slot Mac test](../../../src/serving/cpu_wire_tests/survivors.rs) holds four distinct workers inside granted CPU prefill steps on one listener, engine and byte ledger. The requested context ceilings are 35, 19, 14 and 25 tokens. Their logical charges (7,148 + 6,844 + 6,756 + 6,956 bytes) sum to 27,704. The cap is 34,268: the remaining 6,564 bytes cover a fifth initial charge exactly. That POST still returns JSON 429 `slot_full` and EOF; the ledger is unchanged. The rejected request is not queued.

The second client sends FIN and sees role-only EOF before its worker is released. That epoch retires after 18 grants, leaving exactly 20,860 bytes charged to the three survivors. While all three remain in their original grants, a fresh POST takes the vacated slot on its first attempt. The ledger rises to 27,536 then returns to 20,860. The replacement returns reasoning `CC`, usage 7/2/9 (prompt/completion/total).

| Surviving original | Reasoning bytes | Usage |
|---|---|---|
| First | `BC` | 33/2/35 |
| Third | `CB` | 12/2/14 |
| Fourth | `CC` | 23/2/25 |

Each original socket gets its own stream ID, two committed tokens matching its uninterrupted direct CPU control, `length`, usage, one `[DONE]` and EOF. The ledger returns to zero. Gated workers establish overlapping **live state**, not simultaneous kernel execution, batching or performance.

Run `cargo test --offline --locked --lib serving::cpu_wire_tests::survivors::four_live_requests_share_budget_and_survive_peer_fin -- --exact --nocapture`. Main checkout: exact test and all four reduced CPU wire tests passed; full suite: 131 library + 2 CLI + 2 integration passed, 3 ignored. Format and all-target Clippy passed. Logs: `/local/private-path`; three-file source manifest SHA-256 `380cd1c58f6bc50842d60c6a47f953fea5375c77983117dd012dde5c68509e3c`. All three files compile only in test builds.

These fixtures substitute pack/schema admission, the startup canary and prompt rendering. They do not use the pinned tokenizer metadata, original weights or a GPU. Keep [original G1](../g1-20261129/README.md) and the [unmeasured prepared candidate](../g1-prepared-candidate/README.md) separate.
