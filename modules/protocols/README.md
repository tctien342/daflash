# Protocols and sessions

This module owns DaFlash's HTTP/SSE bindings, request normalization, provider errors, and the operator Panel. The served surface below is the local CPU subset. The contract table describes capabilities beyond that subset; it does not advertise them as implemented.

| ID | Contract |
| --- | --- |
| API-01 | OpenAI Chat Completions and Models, with consistent JSON/SSE output and usage. |
| API-02 | OpenAI Responses create and input-token count; capability-gated storage, retrieval, chaining and cancellation. |
| API-03 | Anthropic Messages, count and Models; provider version and beta gating; ordered content blocks and terminal events. |
| API-04 | Shared rendering and tokenization for count and inference, committed events only, cancellation and accurate usage. |
| API-05 | Versioned schema and fixture matrix; no unimplemented fields, endpoints or beta advertised. |
| API-06 | Normalize request controls and refuse unsupported options, excess context, expired deadlines and overload before engine admission where possible. Keep provider-shaped errors and request IDs. |
| API-07 | An opt-in authenticated Panel reads effective configuration and engine statistics, and applies supported changes to the startup YAML at their declared activation boundary. |

The rated [wire matrix](api-matrix.md) records the served fields, headers and events against the provider contract: accepted, refused with the exact envelope and static message, or ignored, each with the fixture that asserts it at that path and version. It keeps the served subset separate from the roadmap capabilities this binding refuses today.

## Served inference and operations routes

| Method and path | Served subset |
| --- | --- |
| `POST /v1/chat/completions` | Text prompts or [client function calls with call/result history](api-matrix.md#client-function-calls-chat-only); buffered JSON or Chat SSE. At most one of `max_tokens` and `max_completion_tokens`. |
| `POST /v1/messages` | One user message and optional top-level `system`; string or ordered `text` blocks; explicit `max_tokens` required; buffered JSON or named Messages SSE. |
| `POST /v1/messages/count_tokens` | Same text inputs and model/version checks, no sampling, output allowance, streaming or admission. Returns `input_tokens`. |
| `POST /v1/responses` | `input` string or one user message item with string or ordered `input_text` parts, optional nullable `instructions`; requires `model`; accepts `max_output_tokens` and `stream`. |
| `POST /v1/responses/input_tokens` | Same prompt form; omitted or null `model` uses the configured model. No output allowance or admission. Returns `{"object":"response.input_tokens","input_tokens":N}`. |
| `GET /healthz` | Body-free readiness probe: `200 {live,count_ready,text_ready}` even while building. A failed build leaves both readiness flags false. No queue, slot or inference request ID. |
| `GET /v1/engine/stats` | Body-free, `200` with the [OPS-02 v1 envelope](../../src/telemetry/README.md#live-statistics): `version`, `status` (`ok`, `stale`, `unavailable`), `snapshot`, `dropped_events`. No queue, slot or inference request ID. Use measurements as current only for `ok`; null is not zero. |

The unauthenticated listener binds an explicit IPv4 or IPv6 loopback address, with no TLS, browser-origin requests or CORS. `Host` must name loopback or `localhost`. Send one HTTP/1.1 request per connection; POSTs require one decimal `Content-Length` and uncompressed UTF-8 `application/json`. No chunked framing, pipelining or `Expect`. GET probes accept no body (absent or `Content-Length: 0`). Headers are capped at 16 KiB and 64 fields, POST bodies at 1 MiB, and transport workers at eight. Head and body share a 10 s deadline, writes have 5 s, and generation after admission has 30 minutes and an 8 MiB aggregate text bound. Keep the write half open through the terminal: FIN before `End` cancels the request.

The configured model is selected by exact ID. Body-free `GET /v1/models` returns an OpenAI-shaped `{"object":"list","data":[...]}` of local model IDs. A looped alias is listed only when its overlay is loaded and the selected pass count is qualified; this release lists only the base model, even with adapter metadata configured. See the [configured and unconfigured discovery fixture](../../src/wire/panel_tests.rs). The subset is greedy and lossless. If accepted, an explicit `temperature` must be zero. Messages requires exactly one `anthropic-version` of `2023-06-01` or `2026-10-21`, rejects `anthropic-beta`, and ignores `x-api-key` on this local unauthenticated route. Messages rejects `top_p` and `top_k` under both versions, and rejects `temperature` on `2026-10-21`. Chat supports client function calls, not tool execution, generic JSON Schema enforcement or images. Messages and Responses still reject tools and media; general multi-turn history is not advertised. Responses storage, retrieval, chaining and background operations are not served. Counts render and tokenize the same prompt as create without reserving output or admitting a slot.

Output allowances are integers in 1–4096. Chat and Responses use `wire.default_max_tokens` from startup YAML when the client omits the limit (fallback 256); explicit limits win, Messages still requires its own, and count routes are unaffected. Chat's optional `context_limit` caps rendered input plus reserved output, independently of the output allowance. The engine rejects a ceiling above the qualified route or a prompt and allowance above the resolved ceiling.

### Preflight, startup admission and errors

All five POST routes share normalization and the existing 10 s ingress/preflight deadline. Only absent or exact `X-Engine-Quality: lossless` is accepted; empty, duplicate, conflicting or unsupported controls (including body `quality`, `thinking_profile` and `adapters`) fail before admission. The CPU path resolves and renders once; it checks the deadline before resolution and again before state reservation. Counts never take a slot.

During `serve` startup, the listener answers before the model is ready. Chat, Messages create and Responses create can hold a decoded request in the bounded startup queue (at most the configured slot cap). The default wait is 120 s, adjustable via `--startup-admission-seconds <1..600>`. Actual queued time is excluded from the preflight clock; no new 10 s budget is granted. Count routes never queue: they work once `count_ready` is true, before `text_ready` if available. Startup overload or wait expiry returns `429` with `Retry-After: 1`; a failed build returns generic `503 model_unavailable` without internal details. A disconnected queued request never reaches engine admission. The startup queue is separate from the admission/slot and state-byte accounting after readiness.

| Failure | Status / local code |
| --- | --- |
| Schema, unsupported controls or context overflow | `400 invalid_request` |
| Unknown or unqualified model | `404 model_not_found` |
| Ingress/preflight expiry | `408 request_timeout` |
| Body exceeds the inference bound | `413 body_too_large` |
| CPU state charge cannot fit | `400 state_capacity_exceeded` |
| Busy slot or temporary CPU state contention | `429 slot_full` or `429 state_capacity_busy` |
| Startup queue full or wait expired | `429 startup_overload`, `Retry-After: 1` |
| Model not ready/available or unsupported runtime capability | `503 model_unavailable` |

Chat and Responses use an `error` object with `type`, `code`, `message` and the response header `x-request-id`. A recognized Messages target instead uses `{type:"error",error:{type,message},request_id}` and a matching `request-id` header, with provider types such as `invalid_request_error`, `not_found_error`, `request_too_large`, `rate_limit_error` and `api_error`. No quota or state remains charged to a rejected request.

### Committed output

- Chat streams a role chunk, committed content, reasoning or complete indexed tool-call deltas, a finish chunk (`stop`, `length` or `tool_calls`), optional usage with empty `choices`, then `[DONE]`. Buffered Chat collects the same output in one assistant message. Post-header failure emits an error frame without `[DONE]`.
- Messages streams `message_start`, ordered `content_block` events, `message_delta`, and `message_stop`. Local `thinking` is unsigned (`signature` empty). Post-header failure emits `event: error` without a success terminal.
- Responses streams `response.created`, `response.in_progress`, ordered output-item/content-part events and one `response.completed`, `response.incomplete` (output limit) or `response.failed` terminal, with gapless sequence numbers and no `[DONE]`. Local reasoning is `reasoning_text`, not encrypted provider thinking.

Usage carries the rendered prompt count and committed completion count; cache usage is not measured. Disconnect or shutdown closes the stream without fabricating a terminal. The receiver releases slot credit only on bounded delivery or cancellation. See the [wire README](../../src/wire/README.md) for the supported fields, event shapes and fixture scope. Version-matched SDK replay and the broader provider capabilities remain open.

## Operator Panel (API-07)

`daflash serve --config <path> --panel-listen <loopback IP:port>` opts into a separate listener with exact `Host`, optional exact same `Origin` and no CORS. `GET /panel/` serves the packaged Panel API 1.2 document under its inline SHA-256 CSP. `GET /panel/api/status` returns a redacted startup/live configuration snapshot; `GET /panel/api/stats` uses the same OPS-02 publication as the inference probe. `POST /panel/api/apply` accepts only `wire.default_max_tokens`, with an exact Panel API version and a matching YAML base revision. All three API routes require the operator bearer; the inference listener cannot apply configuration. An accepted update persists before it becomes visible to the next request. See [Panel configuration and apply](../../docs/panel-config.md) for compatibility, conflicts and durability semantics.

**Verification:** `cargo test --offline --locked --lib wire`, `--lib serving::startup`, and the reduced [CPU-to-HTTP fixtures](../../src/serving/cpu_wire_tests.rs) exercise loopback transport, startup, preflight, usage, cancellation and Panel boundaries. They do not qualify a model pack, device or provider SDK.
