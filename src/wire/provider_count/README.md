# Local Messages count candidate

**Contracts:** [API-03, API-04, API-05](../../../modules/protocols/README.md), in part. The candidate models the text-only request and success body for `POST /v1/messages/count_tokens`. The M1 binding now serves the live text-only Messages routes in [messages.rs](../messages.rs); this candidate stays the independent, test-only body/version oracle and its 2023-only literal is not the binding's version gate. It is compiled in the library test target only. There is no HTTP dispatcher entry, server default, SDK or advertised capability.

`count(headers, body, model_id, tokenizer)` takes the raw list of already parsed header fields (do not deduplicate it), transport-bounded JSON bytes, and an immutable tokenizer for the given configured ID. It validates the envelope, then matches the ID exactly. It normalizes a present system string to a leading `Role::System`, followed by the single `Role::User`, and passes the messages unchanged to the [generation-input renderer](../../model/chat.rs) used by [CPU Chat](../../serving.rs). The only success body is `{"input_tokens": n}`, where `n` includes the generation prompt framing. The count is local to the supplied QFN tokenizer/template, not a claim about Anthropic model counts.

| Surface | Accepted or rejected |
| --- | --- |
| Version | Exactly one `anthropic-version: 2023-06-01` (case-insensitive field name, exact parsed value). Missing, duplicate, and other values, including `2026-10-21`, return `InvalidVersion`. |
| Beta | Any `anthropic-beta` field, even empty, returns `UnsupportedBeta`. Other HTTP headers are the transport's responsibility. |
| JSON body | Object with `model` (nonblank string, at most 256 bytes), `messages` (exactly one `{"role":"user","content":"..."}`), and optional top-level `system` (string, not null). JSON property order does not matter; duplicate properties (including escaped aliases), malformed JSON, unknown fields, wrong types, and unsupported messages return `InvalidBody`. |
| Unsupported | All block arrays (including text-only), image/document/audio, tool blocks or declarations, thinking, caching, any history, generation/sampling/context fields, and prior response state. This is an allowlist, not a fallback that silently drops unsupported input. |
| Model and renderer | A well-formed request for a different ID returns `UnknownModel`. A renderer failure (e.g. unpinned template or a reserved spelling) returns `Render`; neither error yields a count. |

Header and body validation precede model matching and rendering. The adapter depends on `httparse`, `serde` (dev only for the candidate), `serde_json`, `Message` and the QFN tokenizer/renderer. It owns no state and does not call `ChatEngine::start`, resolve a profile or context budget, acquire a model lease, claim CPU bytes or a slot, or generate. An eventual production caller must supply bounds, provider auth/transport, a ready model and a mapping from typed errors to the provider's error envelope. Those are not part of this seam.

Run `CARGO_BUILD_JOBS=1 cargo test --offline --locked --lib wire::provider_count`. The fixture checks exact rendered bytes and counts with and without system, including real BPE merges and Unicode trimming. Its synthetic tokenizer assumes the template match flag; it does not verify a real metadata digest. Separate failures exercise unpinned templates and reserved spellings. No fixture opens sockets, model data or external captures.

The version literal is pinned by the repository contract, not by a vendored upstream revision or SDK replay. The official schema/SDK fixtures for both versions, provider HTTP errors and the release capability matrix remain open under API-05. Responses and `/v1/responses/input_tokens` (API-02) are not implemented here.
