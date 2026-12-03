# API-05 wire matrix: served endpoints against the provider contract

This matrix describes the local wire binding, with `8e5585c` as the behavior baseline. A row is a contract cell — a
request field, a header, a response schema, an event or a terminal — with what this binding does with
it: accept, refuse with an exact status, envelope and static message, or provably ignore. Each row
names the scripted wire-golden that asserts that specific value at that path and version; the
evidence column is the cell-to-test crosswalk.

- **Evidence.** `wire::tests::<name>` and `wire::tests::api_matrix::<name>` are test functions that
  `cargo test --offline --locked --lib wire` runs. A cited golden asserts the value in its row: status,
  envelope type, local code or provider error type, and the static message where one exists. A golden
  that asserts only a status is cited for that status alone, never for a message.
- **Dates.** Messages cells are grouped by `anthropic-version`. The create section below states the
  shared rules at `2023-06-01`, the difference table carries the `2026-10-21` sampling cells, and the
  count section covers both dates; the fixtures behind those rows loop over both served dates.
- **Dynamic values.** Only locally generated identifiers and the two clocks are dynamic: `req_df_`,
  `msg_df_`, `chatcmpl-df-`, `resp_`, `rs_`, `msg_`, `created` and `created_at`. Fixtures assert an
  identifier prefix, its stability within a response and its difference between responses where
  repeated. Chat `created` is stable across chunks, and Responses `created_at` is stable across the
  opening and terminal response objects. The fixtures do not pin either to a wall-clock value.
- **Numbers.** Prompt counts either pass through the fixture's fixed 54-token value or use the
  synthetic tokenizer and renderer (239, 245 and 259 in the cited cases). The scripted jobs set
  committed completion counts independently of tokenization.
- **Scope.** Framing, method, `Host`/`Origin`, body-size and quality-extension rules are shared by the
  five inference targets and already stated in the [protocol overview](README.md), with
  `wire::tests::rejects_unsupported_fields_and_http_before_admission`,
  `wire::tests::preflight_context_and_quality_reach_every_binding` and
  `wire::tests::recognized_routes_fix_one_request_id_per_request` as evidence. This matrix does not
  repeat them; it rates endpoint fields, headers and output shapes. The [roadmap](#roadmap-owner-handoff)
  identifies capabilities still outside the served subset. The Chat tool cells describe the M3 client-tool slice.
- **Error shorthand.** A bare request-schema message below means HTTP `400`. Chat and Responses
  return `error.type: "invalid_request_error"` and `error.code: "invalid_request"`; Messages returns
  a `type: "error"` envelope with `error.type: "invalid_request_error"` and no `error.code`. These
  defaults apply unless a row specifies another status or error. SSE failures describe the final
  event, not a second HTTP status.

## Rating vocabulary

| Rating | Meaning |
| --- | --- |
| supported | Accepted and observable in the documented shape. |
| rejected | Refused before or at admission with the status, envelope, code/type and static message in the row. |
| ignored | Read by nothing in the binding; the outcome does not depend on it. |
| not served | A capability this binding does not implement; the row records today's exact refusal. |

## Endpoint inventory

| Method and path | Provider surface | Version axis |
| --- | --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions | none |
| `POST /v1/messages` | Anthropic Messages create | `2023-06-01` or `2026-10-21` |
| `POST /v1/messages/count_tokens` | Anthropic token count | same header required; the value selects nothing |
| `POST /v1/responses` | OpenAI Responses create | none |
| `POST /v1/responses/input_tokens` | OpenAI input-token count | none |

`GET /healthz` and `GET /v1/engine/stats` are local probes with their own contracts, not model-surface
cells. Body-free `GET /v1/models` has no inference request ID and returns `200` with
`{"object":"list","data":[...]}`. Each entry has `id`, `object:"model"`, `created` and `owned_by`.
Only a loaded overlay and a qualified pass count can make a looped alias discoverable. With or
without adapter metadata, this slice lists only the base model. See
[`wire::panel_tests::models_discovery_excludes_unloaded_adapters_but_panel_shows_qualified_selectors`](../../src/wire/panel_tests.rs).

## Chat: `POST /v1/chat/completions`

The route has no version selector.

### Request fields

| Field | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `anthropic-version`, `x-api-key`, `Authorization` | ignored | the same request with or without these headers returns the same body apart from the generated ID and timestamp | `wire::tests::api_matrix::chat_ignores_unread_headers_and_rejects_unsupported_fields_and_media` |
| `model` | supported | exact configured ID; any other identity is `404 model_not_found` | `wire::tests::engine_preflight_rejections_never_start_an_event_stream` |
| `model` missing, non-string, blank or over 256 bytes | rejected | `400 invalid_request_error`/`invalid_request`; `model must be a string` or `model must be nonblank and at most 256 bytes` | `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `messages` as `[user]` or `[system, user]` | supported | decoded into the shared renderer | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream`, `wire::tests::api_matrix::chat_system_and_user_reach_the_renderer` |
| Invalid `messages` on the text path | rejected | `messages must contain one user, optionally preceded by one system message`; `only [user] or [system, user] is supported`; `each message must be an object`; `role must be a string` | `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `message.content` | string, or ordered text and inline PNG parts on the opt-in route | image content requires a single user turn, optionally preceded by a system string | `wire::tests::image_route::image_chat_and_messages_use_typed_hooks_and_expanded_usage` |
| `message.name` and other members | rejected | `unsupported message field "name"` | `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `max_tokens` or `max_completion_tokens` | supported, 1–4096 | at most one: both is `use only one of max_tokens and max_completion_tokens`; out of range is `the output token limit must be an integer from 1 to 4096` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream`, `wire::tests::api_matrix::chat_system_and_user_reach_the_renderer`, `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `temperature` | supported only `0` | any other value is `400`: `only temperature=0 (greedy) is supported` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream`, `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `context_limit` | supported | positive integer; caps rendered prompt plus reserved output independently of the allowance; one over the ceiling is `400` with a message naming the context ceiling | `wire::tests::total_context_ceiling_is_separate_from_output_limit_on_the_wire`, `wire::tests::binding_context_totals_admit_the_ceiling_and_reject_both_neighbours`, `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `stream` | supported, boolean | default false; a non-boolean is `stream must be a boolean` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream`, `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `stream_options.include_usage` | supported with `stream: true` | adds one usage-only chunk after the finish chunk; without it no chunk carries `usage`; without `stream` it is `stream_options must be an object and requires stream=true`; a non-boolean member is `include_usage must be a boolean`; an unknown member is `unsupported stream_options field "new_field"` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream`, `wire::tests::api_matrix::chat_ignores_unread_headers_and_rejects_unsupported_fields_and_media`, `wire::tests::api_matrix::chat_schema_cells_carry_static_messages` |
| `stop`, `n`, `response_format` | not served (no integration in progress) | `400 invalid_request_error`/`invalid_request`, `unsupported Chat field "<field>"`, probed individually | `wire::tests::api_matrix::chat_ignores_unread_headers_and_rejects_unsupported_fields_and_media` |
| `image_url` content parts | opt-in inline `data:image/png;base64,` URI, detail omitted or `auto` | `503` with Vision disabled; `400` for remote URLs or combined tools and media | `wire::tests::image_route::image_chat_and_messages_use_typed_hooks_and_expanded_usage`; `wire::tests::api_matrix::chat_ignores_unread_headers_and_rejects_unsupported_fields_and_media` |

### Client function calls (Chat only)

The tools path accepts text and bounded call/result history. It does not execute functions, support
hosted tools, claim full JSON Schema validation, or accept image parts alongside tools. The client
runs the function and sends the result in a new request.

| Field | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `tools` | supported | one to 64 `{type:"function",function:{name,description?,parameters?}}` definitions; parameters, when non-null, must be a JSON object | `wire::chat::tests::choice_modes_scope_what_the_engine_advertises`, `wire::chat::tests::buffered_response_carries_the_tool_calls_message` |
| Empty or oversized `tools`, non-function tool, `function.strict` | rejected | `tools must be an array of one to 64 functions`; `only function tools are supported`; `unsupported function field "strict"` | `wire::tests::api_matrix::chat_tool_schema_rejections_are_exact` |
| `tool_choice` | supported | default `auto`; `none` advertises no functions, `auto` and `required` advertise the supplied functions, and `{type:"function",function:{name}}` advertises only the named function | `wire::chat::tests::stream_publishes_one_delta_per_validated_call`, `wire::chat::tests::choice_modes_scope_what_the_engine_advertises` |
| Invalid `tool_choice` | rejected | `tool_choice must be auto, none, required or a named function`; `a required or named tool choice needs at least one definition`; `tool_choice names a function the request does not advertise` | `wire::tests::api_matrix::chat_tool_schema_rejections_are_exact` |
| `parallel_tool_calls` | supported | boolean, default `true`; `false` permits at most one new call in the turn | `wire::chat::tests::choice_modes_scope_what_the_engine_advertises`, `serving::tests::a_single_call_limit_never_publishes_a_second` |
| Non-boolean `parallel_tool_calls` | rejected | `parallel_tool_calls must be a boolean` | `wire::tests::api_matrix::chat_tool_schema_rejections_are_exact` |
| Prior assistant calls and tool results | supported | replay the assistant message, then one `{role:"tool",tool_call_id,content}` with string content per call, in order; IDs must match | `wire::chat::tests::a_published_message_roundtrips_as_history`, `wire::chat::tests::next_turn_results_bind_to_the_prior_call_ids` |
| Assistant message without calls; incorrect result ID | rejected | `an assistant message must carry the calls it made`; an ID mismatch reports `tool result "<provided>" does not answer the pending call "<expected>"` | `wire::tests::api_matrix::chat_schema_cells_carry_static_messages`, `wire::chat::tests::next_turn_results_bind_to_the_prior_call_ids` |

### Success response and events

Buffered: `{id, object:"chat.completion", created, model, choices:[{index, message:{role, content,
reasoning_content?}, finish_reason}], usage}`. `id` is locally generated as `chatcmpl-df-…` and the
fixture asserts its `chatcmpl-` prefix; `reasoning_content` appears when reasoning was committed;
`usage` is `{prompt_tokens, completion_tokens, total_tokens,
prompt_tokens_details:{cached_tokens:0}}`
(`wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream`).

| Event or field | Rating | Shape | Evidence |
| --- | --- | --- | --- |
| SSE order | supported | role-only chunk (`delta:{role:"assistant"}`), committed `reasoning_content`/`content` deltas in commit order, finish chunk with `delta:{}`, optional usage-only chunk (`choices:[]`), then `data: [DONE]` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream` |
| Buffered tool calls | supported | `message.tool_calls` entries carry `id`, `type:"function"` and `function:{name,arguments}`; arguments are JSON object text, not an embedded object. A call-only message has `content:null`. No streaming index is present. | `wire::chat::tests::buffered_response_carries_the_tool_calls_message`, `wire::chat::tests::a_published_message_roundtrips_as_history` |
| Tool-call SSE | supported | one complete `delta.tool_calls` entry per committed call with zero-based `index`, after the role chunk and in commit order; finish then `[DONE]` | `wire::chat::tests::stream_publishes_one_delta_per_validated_call` |
| Chunk identity | supported | chunks repeat one `id`, `created` and `model`; `object` is `chat.completion.chunk` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream` |
| Usage members in chunks | supported | absent unless `stream_options.include_usage` is true; with it, the finish chunk keeps `usage: null` and one usage-only chunk follows with `choices: []` | `wire::tests::api_matrix::chat_ignores_unread_headers_and_rejects_unsupported_fields_and_media` (absent), `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream` (present) |
| Post-header failure | rejected | `data:` error frame with `generation_failed` and no usage or `[DONE]`; the buffered form is `500` with the same code | `wire::tests::engine_failure_has_no_success_terminal_or_usage` |

### Stop reasons

| `FinishReason` | `finish_reason` | Evidence |
| --- | --- | --- |
| `Stop` with no calls | `stop` | `wire::tests::immediate_stop_is_valid_with_zero_committed_tokens` |
| `Stop` after a tool call | `tool_calls` | `wire::chat::tests::buffered_response_carries_the_tool_calls_message`, `wire::chat::tests::stream_publishes_one_delta_per_validated_call` |
| `Length` | `length` | `wire::tests::chat_sse_first_committed_deltas_finish_usage_done_match_nonstream` |

## Messages create: `POST /v1/messages` at `2023-06-01`

### Version and header cells

| Cell | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `anthropic-version: 2023-06-01` | supported | required; header name is case-insensitive, value exact | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| Missing header, or any other value | rejected | `400 invalid_request_error`, `anthropic-version must be exactly one 2023-06-01 or 2026-10-21 value` | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| Duplicate `anthropic-version` | rejected | `400 invalid_request_error`, `duplicate anthropic-version header` | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| `anthropic-beta` (any value, even empty) | rejected | `400 invalid_request_error`, `anthropic-beta is not supported`; no beta is advertised | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| `x-api-key` | ignored | unread; the same body with and without a bogus credential returns the same result apart from the dynamic message identifier | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |

### Request fields

These decode the same way at both served dates; the sampling cells are the only date-dependent rows and
are listed in the `2026-10-21` differences table below.

| Field | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `model` | supported | exact configured ID; unknown `404 not_found_error`, unready `503 api_error` | `wire::tests::api_matrix::messages_model_resolution_holds_at_both_dates` |
| `model` missing, non-string, blank or over 256 bytes | rejected | `400 invalid_request_error`, `model must be a string` or `model must be nonblank and at most 256 bytes` | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages` |
| `messages` exactly one user message with string `content` | supported | the single user turn reaches the shared renderer | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` (both dates) |
| `messages` with ordered `text` blocks as `content` | supported | blocks are concatenated without separators before the shared renderer; the block form counts to the same golden | `wire::tests::api_matrix::messages_count_takes_no_generation_field_at_either_version` (both dates), `wire::tests::messages_count_matches_generation_usage_on_identical_content` (create usage) |
| `messages` not an array or not length one | rejected | `messages must be an array with exactly one user message` / `messages must contain exactly one user message` | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages` |
| `role` other than `user` (probed with `assistant`) | rejected | `only one user message is supported; use the top-level system field`; a missing role is `role must be a string` | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages`, `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `content` missing, empty array, non-text block or extra member | rejected | `content is required`; `content must be a string or a nonempty array of text blocks`; `only text content blocks are supported`; `text must be a string`; `unsupported message field "name"` | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages`, `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `system` ordered `text` blocks | supported | becomes the system turn before the user message, at both dates | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` |
| `system` string | supported | becomes the system turn; its 259-token count equals the create usage at both dates | `wire::tests::api_matrix::messages_count_takes_no_generation_field_at_either_version` |
| `system` of another type, including `null` | rejected | `system must be a string or a nonempty array of text blocks` | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages` |
| `text` block carrying `cache_control` | not served | `unsupported content block field "cache_control"` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `max_tokens` | supported, required, 1–4096 | missing is `max_tokens is required`; out of range `max_tokens must be an integer from 1 to 4096` | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages` |
| `stream` | supported, boolean | default false; a non-boolean is `stream must be a boolean` | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions`, `wire::tests::api_matrix::messages_schema_cells_carry_static_messages` |
| `temperature` | supported only `0` | `0` is accepted; any other value is `400`, `only temperature=0 (greedy) is supported` | `wire::tests::api_matrix::messages_sampling_cells_differ_by_version` |
| `top_p`, `top_k` | rejected | `400`, `only greedy sampling is supported on this route` | `wire::tests::api_matrix::messages_sampling_cells_differ_by_version` |
| `tools` in the Anthropic shape | not served (no integration in progress) | `400`, `unsupported Messages field "tools"` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `tool_choice` | not served | `400`, `unsupported Messages field "tool_choice"` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `thinking` | not served | `400`, `unsupported Messages field "thinking"` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `stop_sequences` | not served | `400`, `unsupported Messages field "stop_sequences"` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `metadata` as an unknown member | rejected | `400`, `unsupported Messages field "metadata"`; an unknown member is named the same way | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages` |
| `image` blocks | opt-in base64 `image/png` in the user message; both supported versions | `usage.input_tokens` includes the expanded image cells and wrappers; `503` with Vision disabled | `wire::tests::image_route::image_chat_and_messages_use_typed_hooks_and_expanded_usage`; `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `document` blocks | not served | `400`, `only text content blocks are supported` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `tool_use`, `tool_result` blocks | not served | `400`, `only text content blocks are supported` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| Multi-turn history | not served | two user turns is `messages must contain exactly one user message`; a lone assistant turn is `only one user message is supported; use the top-level system field` | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |

### Success schema

Buffered: `{id:"msg_df_…", type:"message", role:"assistant", model, content, stop_reason,
stop_sequence:null, usage:{input_tokens, output_tokens}}`. `content` preserves commit order, with a
`thinking` block (`signature: ""` — locally generated reasoning, not verifiable provider thinking) and
a `text` block; `usage.input_tokens` is the engine's rendered count and `usage.output_tokens` the
committed completion (`wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions`,
`wire::tests::messages_count_matches_generation_usage_on_identical_content`).

### Events and terminals

| Event | Rating | Shape | Evidence |
| --- | --- | --- | --- |
| SSE order | supported | `message_start`, then per block `content_block_start`, `content_block_delta`+, `content_block_stop`, then `message_delta`, then `message_stop` | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` |
| `message_start` | supported | `message:{id, type:"message", role:"assistant", model, content:[], stop_reason:null, stop_sequence:null, usage:{input_tokens:N, output_tokens:0}}` | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` |
| `content_block_start` | supported | thinking `{type:"thinking", thinking:"", signature:""}` or text `{type:"text", text:""}`, with `index` counting blocks from zero | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` |
| `content_block_delta` | supported | `{type:"thinking_delta", thinking}` or `{type:"text_delta", text}`; an empty delta publishes nothing and opens no block; no `signature_delta` is produced | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` |
| `message_delta` | supported | `{delta:{stop_reason, stop_sequence:null}, usage:{output_tokens:N}}` at both dates | `wire::tests::api_matrix::messages_terminal_cells_hold_at_both_dates` |
| `message_stop` | supported | `{type:"message_stop"}`; the stream ends here, with no sentinel, at both dates | `wire::tests::api_matrix::messages_terminal_cells_hold_at_both_dates` |
| Post-header failure | rejected | `event: error` carrying `{type:"error", error:{type, message}}` with no `request_id`, then close; no `message_delta` or `message_stop` at either date; the buffered form is the provider's `500 api_error` | `wire::tests::api_matrix::messages_terminal_cells_hold_at_both_dates` |

### Stop reasons

| `FinishReason` | `stop_reason` | Evidence |
| --- | --- | --- |
| `Stop` | `end_turn` | `wire::tests::messages_create_streams_and_buffers_the_same_blocks_across_versions` |
| `Length` | `max_tokens` | `wire::tests::api_matrix::messages_terminal_cells_hold_at_both_dates` |

## Messages create: `POST /v1/messages` at `2026-10-21`

Schema, success body, events, terminals and stop reasons are the same as `2023-06-01`; the fixtures
cited above run both dates. Only the sampling cells differ, and each control is probed alone:

| Cell | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `anthropic-version: 2026-10-21` | supported | required, same header rules as the older date | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| `temperature` | rejected | `400 invalid_request_error`, `temperature, top_p and top_k are not accepted with anthropic-version 2026-10-21` | `wire::tests::api_matrix::messages_sampling_cells_differ_by_version` |
| `top_p` | rejected | same static message | `wire::tests::api_matrix::messages_sampling_cells_differ_by_version` |
| `top_k` | rejected | same static message | `wire::tests::api_matrix::messages_sampling_cells_differ_by_version` |
| `temperature: 0` | rejected | same static message; the greedy value is a sampling control under this date | `wire::tests::api_matrix::messages_sampling_cells_differ_by_version` |

## Messages count: `POST /v1/messages/count_tokens` at both dates

### Request fields

| Cell | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `anthropic-version` | supported (required; the value selects nothing) | the header must be exactly one of the two values — missing, other and duplicate are refused — but its value selects no decoding or counting behavior: one body counts the same at both dates | `wire::tests::api_matrix::messages_count_takes_no_generation_field_at_either_version`, `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| `x-api-key` | ignored | unread; the same body with and without it counts identically at both dates | `wire::tests::api_matrix::messages_version_and_credential_header_cells` |
| `model`, `system`, `messages` | supported | same decoding and renderer as create; the shared field refusals are asserted on this target at both dates | `wire::tests::api_matrix::messages_schema_cells_carry_static_messages`, `wire::tests::messages_count_matches_generation_usage_on_identical_content` |
| `model` unknown or unready | rejected | `404 not_found_error` / `503 api_error` in the provider envelope at both dates; the engine resolves the identity | `wire::tests::api_matrix::messages_model_resolution_holds_at_both_dates` |
| `max_tokens`, `stream`, `temperature`, `top_p`, `top_k` | rejected individually at both dates | `400 invalid_request_error`, `unsupported Messages count field "<field>"` | `wire::tests::api_matrix::messages_count_takes_no_generation_field_at_either_version` |
| `image` blocks | opt-in base64 `image/png`, same prompt validation and expansion as create | `input_tokens` matches create usage; no projector execution or slot admission; `503` with Vision disabled | `wire::tests::image_route::image_chat_and_messages_use_typed_hooks_and_expanded_usage`; `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| `document`, `tool_use`, `tool_result` blocks | not served | `400`, `only text content blocks are supported` at both dates | `wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape` |
| Rendered prompt above the ceiling | rejected | `400 invalid_request_error`; the message includes the required prompt count and context ceiling, with no output reserved | `wire::tests::api_matrix::messages_count_checks_context_at_both_dates` |
| Admission | not applicable | no slot, no state charge, no output allowance | `wire::tests::messages_count_matches_generation_usage_on_identical_content` |

### Success schema

`{"input_tokens": N}` with no `object` member. The 245-token Unicode user-turn golden is asserted for
the string and block forms at both dates; the 259-token system-turn golden is asserted for the string
and block forms and agrees with the create usage
(`wire::tests::messages_count_matches_generation_usage_on_identical_content`,
`wire::tests::api_matrix::messages_count_takes_no_generation_field_at_either_version`).

## Responses create: `POST /v1/responses`

### Request fields

| Field | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `model` | supported, required | missing or `null` is `model is required`; non-string/non-null is `model must be a string or null`; an unknown identity is `404 model_not_found` | `wire::tests::api_matrix::responses_schema_cells_carry_static_messages`, `wire::tests::responses_create_rejects_unsupported_input_before_admission` |
| `input` as a string | supported | one user text turn | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| `input` as one message item with `input_text` parts, `type` omitted or `"message"` | supported | `role` must be `user`, parts concatenated without separators; an omitted `type` is accepted | `wire::tests::responses_count_matches_create_usage_on_identical_content`, `wire::tests::api_matrix::responses_nullable_and_omitted_forms_succeed` |
| Other `input` shapes | rejected | `input is required`; `input must be a string or an array with one user message item`; `input must contain exactly one user message item`; `each input item must be an object`; `only one user message input item is supported; use instructions for a system message`; `content is required`; `content must be a string or a nonempty array of input_text blocks`; `text must be a string` | `wire::tests::api_matrix::responses_schema_cells_carry_static_messages` |
| `instructions` string or `null` | supported | a string becomes the system turn; `null` and absent are the same and are echoed as `null` | `wire::tests::api_matrix::responses_nullable_and_omitted_forms_succeed`, `wire::tests::responses_count_matches_create_usage_on_identical_content` |
| `instructions` of another type | rejected | `instructions must be a string or null` | `wire::tests::api_matrix::responses_schema_cells_carry_static_messages` |
| `max_output_tokens` | supported, 1–4096 | omitted uses the startup default (fallback 256, echoed as `max_output_tokens`); out of range is `max_output_tokens must be an integer from 1 to 4096` | `wire::tests::responses_terminal_states_and_failure_leave_no_success_event`, `wire::tests::api_matrix::responses_schema_cells_carry_static_messages` |
| `stream` | supported, boolean | default false; non-boolean is `stream must be a boolean` | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output`, `wire::tests::api_matrix::responses_schema_cells_carry_static_messages` |
| `tools` in the Responses function shape | not served | `400`, `unsupported Responses field "tools"` | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `previous_response_id` | not served | `400`, `unsupported Responses field "previous_response_id"`; no chained context is resolved | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `store` | not served | `400`, `unsupported Responses field "store"`; nothing is persisted or retrievable | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `background` | not served | `400`, `unsupported Responses field "background"` | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `input_image` part | not served | `400`, `only input_text content blocks are supported` | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `function_call` item | not served | `400`, `only one user message input item is supported` | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| Model the engine cannot resolve, or a prompt it refuses | rejected | `404 model_not_found`; `400 invalid_request` for the refused prompt | `wire::tests::responses_create_rejects_unsupported_input_before_admission` |

### Success schema and usage

Buffered: `{id:"resp_…", object:"response", created_at, status, error, incomplete_details,
instructions, max_output_tokens, model, output, usage}`. `output` preserves commit order with a
`reasoning` item (`summary: []`, `content:[{type:"reasoning_text", text}]`) and a `message` item
(`role:"assistant"`, `content:[{type:"output_text", text, annotations: [], logprobs: []}]`). Usage is
`{input_tokens, input_tokens_details:{cached_tokens:0}, output_tokens, total_tokens}` with the total as
the sum; no cache is consulted and reasoning is not split out
(`wire::tests::responses_create_streams_and_buffers_the_same_committed_output`).

### Events and terminals

| Event | Rating | Shape | Evidence |
| --- | --- | --- | --- |
| Event order | supported | `response.created`, `response.in_progress`, then per item `response.output_item.added`, `response.content_part.added`, deltas (`response.reasoning_text.delta` or `response.output_text.delta`), `response.reasoning_text.done` or `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, then one terminal | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| Envelope | supported | named SSE events whose `type` member equals the event name and whose `sequence_number` is gapless from zero; no `[DONE]` sentinel | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| Opening response object | supported | `status:"in_progress"`, `output:[]`, `error:null`, `incomplete_details:null`, `usage:null`, echoed `model`, `max_output_tokens`, `instructions` | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| Added item | supported | `status:"in_progress"` with `content:[]`; `content_part.added` contributes the single part | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| Item and part fields | supported | message item carries `annotations:[]` and `logprobs:[]`; reasoning item carries `summary:[]` | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| `response.output_item.done` | supported | equals the terminal response's `output` at that index | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| Terminal, output limit | supported | `response.incomplete` with `status:"incomplete"` and `incomplete_details:{reason:"max_output_tokens"}`; the open item is `incomplete`; no `response.completed` | `wire::tests::responses_terminal_states_and_failure_leave_no_success_event` |
| Terminal, runtime failure | rejected | `response.failed` with `status:"failed"`, `error:{code:"server_error", message}`, `usage:null`; closed items stay `completed`, the open item is `incomplete` without a done event; the buffered form is `500 generation_failed` | `wire::tests::responses_terminal_states_and_failure_leave_no_success_event` |

### Stop reasons

| `FinishReason` | Terminal | `status` | Evidence |
| --- | --- | --- | --- |
| `Stop` | `response.completed` | `completed` | `wire::tests::responses_create_streams_and_buffers_the_same_committed_output` |
| `Length` | `response.incomplete` | `incomplete` (`reason: max_output_tokens`) | `wire::tests::responses_terminal_states_and_failure_leave_no_success_event` |
| runtime failure | `response.failed` | `failed` | `wire::tests::responses_terminal_states_and_failure_leave_no_success_event` |

## Responses count: `POST /v1/responses/input_tokens`

| Cell | Rating | Exact wire result | Evidence |
| --- | --- | --- | --- |
| `input` string or one user item with `input_text` parts | supported | returns the rendered prompt length for equivalent text; optional string `instructions` adds a system turn | `wire::tests::responses_count_matches_create_usage_on_identical_content` |
| `model` omitted or `null` | supported | counts against the configured model; the two forms return the same body | `wire::tests::responses_input_tokens_counts_the_shared_renderer_without_admission`, `wire::tests::api_matrix::responses_nullable_and_omitted_forms_succeed` |
| `instructions: null` | supported | no system turn; adds nothing to the count | `wire::tests::api_matrix::responses_nullable_and_omitted_forms_succeed` |
| `model` explicit and unknown | rejected | `404 model_not_found`; the engine resolves the identity | `wire::tests::responses_input_tokens_counts_the_shared_renderer_without_admission` |
| `max_output_tokens`, `stream`, `context_limit`, `store`, `tools`, `previous_response_id`, `background` | rejected individually | `400 invalid_request`, `unsupported Responses count field "<field>"` | `wire::tests::api_matrix::responses_schema_cells_carry_static_messages`, `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `input_image` part | not served | `400`, `only input_text content blocks are supported` | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| `x-api-key` | ignored | the count response is identical with and without the header | `wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name` |
| Admission | not applicable | no slot, no state charge, no output allowance | `wire::tests::responses_input_tokens_counts_the_shared_renderer_without_admission` |

Success schema: `{"object":"response.input_tokens","input_tokens":N}`. The plain-text golden is 239
tokens (`wire::tests::responses_input_tokens_counts_the_shared_renderer_without_admission`); 245 and 259
are the forms shared with the create and Messages fixtures
(`wire::tests::responses_count_matches_create_usage_on_identical_content`).

## Roadmap: owner handoff

The opt-in CPU route handles only inline PNG in a single user turn. See the
[vision encoder notes](../../src/vision/README.md) for the flags and format bounds.
The capabilities below have no claim of implementation.
- **Not in an active integration — Responses tools and images:** `unsupported Responses field "tools"`,
  `only input_text content blocks are supported`, and `only one user message input item is supported`
  for a provider `function_call` item
  (`wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name`).
- **Not in an active integration — Responses chaining, storage and background:**
  `unsupported Responses field "<field>"` for `previous_response_id`, `store` and `background`, and the
  count names the same fields in its own context
  (`wire::tests::api_matrix::responses_roadmap_cells_are_rejected_by_name`).
- **Messages tool fields and remaining controls** stay refused by name before the engine, with no owner
  claimed here: `tools`, `tool_choice`, `thinking`, `stop_sequences`, `cache_control` blocks and
  multi-turn history (`wire::tests::api_matrix::messages_tools_and_media_cells_match_the_provider_shape`).
  `anthropic-beta` is refused as a header
  (`wire::tests::api_matrix::messages_version_and_credential_header_cells`).
- **Authentication and transport** are not modelled: the listener is loopback plaintext, browser
  `Origin` is refused, and credentials are unread. No SDK replay, real-model parity or device backend
  is claimed by any fixture here; those belong to the device, model or SDK evidence recorded in the
  [acceptance plan](../../docs/acceptance.md).
