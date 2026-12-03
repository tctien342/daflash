# Web Panel configuration and hot apply

**API-07 · Release target.** An operator can inspect every engine setting in the DaFlash Web Panel and change any setting the running engine can safely apply. Startup and the Panel share one operator-selected YAML file (default `daflash.yaml`) and one typed configuration schema. The runtime publishes the active revision and each setting's effective value, mutability and reason when unavailable. Defaults may be omitted from YAML. Keep request-specific overrides, secret values, session data and transient autotuner measurements out of the Panel's persisted defaults. Preserve secret references and unrelated settings when saving.

## Startup YAML subset

[`src/config`](../src/config/README.md) reads that file through a std-only codec. It accepts one UTF-8 document of two-space block mappings, scalar values, `- ` block lists and `#` comments. Everything else fails closed rather than being approximated: anchors, aliases, tags, flow collections, block scalars, directives, document markers, multiple documents, tabs, raw control characters, odd indentation, unquoted hashes and ambiguous scalars are errors. A key is a plain ASCII name of letters, digits, `_`, `.` or `-`. An unknown, repeated or misindented key is an error, and style is semantic, so a quoted value is never re-read as a plain one.

The read is bounded: a file above 256 KiB, a scalar above 64 KiB, more than 4096 entries or nesting deeper than eight blocks is rejected. Parsing and loading do not write; the apply store owns persistence and the exact bytes it replaces. An error names an enumerated setting path or says only that a key is unknown, a static reason and, for syntax, a line number. No value or document key from the file appears in an error, in `Debug` output or in status, so a malformed secret reference or an attacker-chosen key cannot leak.

Known startup fields:

| Path | Type and bounds | Default |
|---|---|---|
| `profiles.context_limit` | plain decimal, 1–4096 tokens | unset; startup supplies it |
| `slots.limit` | plain decimal, 1–4 | 4 |
| `scheduler.state_budget_mib` | plain decimal, at least 1; the byte budget must not overflow | 1024 |
| `panel.operator_token_ref` | `env:NAME`, uppercase ASCII letters, digits and `_`, at most 128 bytes, no leading digit | unset |
| `wire.default_max_tokens` | plain decimal, 1–4096 tokens | 256 |
| `daflash_meta.revision` | canonical plain decimal without leading zeros | 0 |

A list, a nested mapping or a quoted scalar in a field that takes a plain scalar is rejected. Startup resolves the reference and never stores the credential. `daflash_meta.revision` is the operator's persisted revision; a wire revision derived from these bytes is the store's decision, not the codec's. Sections and fields without a descriptor and a real caller are rejected, so a save cannot silently drop or duplicate an unrelated operator section. The proposed status entry is `path`, `effective`, `secret`, `mutable` and a static `reason`; the apply/status work publishes it.

## Looped adapter metadata

The optional `looped_adapter` section declares one overlay for the configured base model. It is read only at startup and cannot be hot-applied:

```yaml
looped_adapter:
  path: /opt/daflash/overlays/looped.safetensors
  sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
  base_revision: base-release-revision
  default_passes: 2
  max_passes: 4
  qualified_passes:
    - 1
    - 3
```

The path and base revision are required unquoted nonempty scalars (at most 4096 and 256 bytes, respectively). The required digest is exactly 64 lowercase hexadecimal digits. Pass counts are positive plain decimal integers bounded by `u32::MAX`; `max_passes` is required and `default_passes` defaults to 2 and cannot exceed the maximum. List at most 64 qualified pass counts in strictly ascending order without leading zeros, each at or below the maximum. Omit `qualified_passes` to declare no qualified passes. An in-range default absent from the list does not create a bare `:looped` alias.

Parsing does not read the adapter file or verify the declared digest or base revision. The authenticated status response adds `looped_adapters`: an empty list or a read-only entry with the base model ID, `configured:true`, `loaded:false`, pass counts, and qualified model selectors. The Panel shows configured and loaded separately. It does not expose the path, expected digest or base revision. Public `GET /v1/models` excludes unloaded aliases, even if their passes are declared qualified. See [PRO-07](../modules/profiles/README.md).

## Startup boot and the Panel listener

`daflash serve` and the Panel fixtures call one boot path in [`src/wire`](../src/wire/README.md). It merges the command line over the YAML file into one typed `EffectiveSettings`, binds both loopback sockets with the startup shell before model work begins, and joins both listeners on shutdown.

| Setting | CLI flag | YAML path | Default |
|---|---|---|---|
| Context limit | `--context <1..4096>` | `profiles.context_limit` | none; one source is required |
| Slot cap | `--slots <1..4>` | `slots.limit` | 4 |
| CPU state budget | `--state-budget-mib <MiB>` | `scheduler.state_budget_mib` | 1024 |
| Default output allowance | — | `wire.default_max_tokens` | 256 |
| Persisted revision | — | `daflash_meta.revision` | 0 |
| Operator token reference | — | `panel.operator_token_ref` | required when the Panel is enabled |

Precedence: a CLI flag wins over the same YAML field, an omitted flag keeps the YAML value, and an omitted YAML field keeps the default. Context has no default, so startup fails when neither source names it. `--config <path>` alone selects the YAML file and keeps the legacy single inference listener. `--panel-listen <numeric loopback IP:port>` is opt-in and requires `--config`; a non-loopback address is rejected.

With the Panel enabled, startup resolves only `panel.operator_token_ref` (`env:NAME`) and requires exactly 64 lowercase hex characters. The token and the reference never appear in status, an error, a log line or `Debug` output; an unset environment variable or an unqualified value fails startup. A disabled Panel never reads the environment.

The Panel listener is a separate loopback socket from inference. It accepts only an exact `Host` equal to the address it bound and, when present, an exact same `Origin` (`http://<authority>`), and it never sends a CORS header. `GET /panel/` serves the packaged self-contained HTML with its `<meta name="daflash-panel-api" content="1.2">` declaration and a `Content-Security-Policy` that authorizes exactly its inline style and both inline script blocks by SHA-256 hash. The three authenticated routes require `Authorization: Bearer <token>`: `GET /panel/api/status` returns redacted effective settings and revision, `GET /panel/api/stats` returns the engine's OPS-02 v1 envelope, and `POST /panel/api/apply` changes only the default output allowance. Other targets or methods are unavailable (`404` or `405` with the allowed method).

An occupied Panel port fails startup and releases the inference port. Shutdown closes both listeners and joins both accept loops; an active inference request ends without a success terminal. Starting the server and reading status or statistics never writes YAML. HTML override and automatic YAML reload are not implemented.

Verification: `cargo test --offline --locked --lib wire::panel` drives the shared boot entry with a fixture engine factory. It covers the YAML context at the limit and one above it, CLI-over-YAML precedence, the redacted status, missing and mismatched bearer tokens (`401`), packaged bytes and CSP hashes, exact Host and Origin, a GET head with trailing bytes, a fake credential environment that observes zero lookups while the Panel is disabled, no default Panel listener, an unchanged YAML file, an occupied Panel port rolling the inference bind back after the engine was built, and joint stop cancelling an active inference request and freeing both ports. For the statistics route it scripts the producer envelope, counts its reads and covers an unauthenticated, wrong, duplicated or foreign request reaching no producer, each v1 state forwarded unchanged with `no-store`, and one static error for an unsupported envelope. `node --test web/panel/model.test.mjs` adds an offline read-model fixture: row mapping with both windows' nonzero TTFT and ITL quantiles, measured `0` against unknown `null`, the listener's exact unsupported-version body and malformed error bodies, the status line, a rejected handshake, a hidden tab, a stalled request and a reply that settles after a stop. Override reload, live-engine and browser acceptance remain open.

## Built-in Panel and optional HTML override

By default the management listener serves the self-contained HTML packaged with the running binary. Starting the engine creates no Panel file. The optional serve flag `--panel-override <path>` selects a trusted operator-owned HTML file with inline styles and scripts. Resolve a relative path against the process working directory at startup. The engine only reads this file. Report the active source (built-in or override), API version, UI content revision and last load error in management diagnostics.

### Panel API compatibility

Both the built-in HTML and every override declare their required management API using exactly one tag such as `<meta name="daflash-panel-api" content="1.1">`. Major versions cover breaking changes to routes, schemas or semantics. Minor versions add compatible features. Accept a declared major that the server implements and a required minor at or below the supported minor for that major. Keep the engine release, API version, HTML content hash and YAML revision independent. Build the default HTML and the server's supported-version declaration from the same release contract. Publish a changelog with API changes and migration instructions.

Panel API changelog:

| Version | Change | Migration |
|---|---|---|
| `1.0` | Packaged document, `GET /panel/` and authenticated `GET /panel/api/status`. | — |
| `1.1` | Adds authenticated `GET /panel/api/stats` with the independent OPS-02 v1 envelope. | Additive for read-only clients. |
| `1.2` | Adds `POST /panel/api/apply` and status fields for the one editable output allowance. | Existing reads still work. Writes require exact API `1.2`; reload an old tab before writing. |

Validate the tag before serving override bytes. On startup, a missing file, malformed tag or incompatible version selects the bundled UI and produces an actionable diagnostic with the required and supported versions. During an edit, retain the last good UI compatible with the running server. Watch the override's parent directory for a corrected file and editor rename operations. Never change an operator's version tag automatically. A stale tab from before an engine upgrade must also be safe: management mutations carry the UI's declared API version. Reject a missing or incompatible version before mutation with a typed compatibility error and a reload hint. Keep authentication and the existing YAML revision conflict check independent.

### Installing and updating an override

1. Obtain the matching self-contained `panel.html` from the engine release artifacts. Each release ships the same default document it embeds and its SHA-256. Keep a pristine copy as the baseline for your customizations.
2. Edit a copy of the HTML and CSS and start `daflash serve` with its ordinary model arguments plus `--panel-override /path/to/custom-panel.html`. Verify the management diagnostics report the override. Styling alone preserves its API declaration.
3. On upgrade, read the Panel API changelog and compare the old pristine template, your edited copy and the new release template. Apply your style changes to the new template or migrate custom API calls and test them against the new contract before changing the declaration. Save to a sibling temporary file and rename over the selected path. Omit the flag at a future startup to use the packaged default.

### Live edits and acceptance

Serve stable, validated bytes through the management listener. Coalesce filesystem notifications, use periodic metadata checks as a fallback, and validate document completeness and inline script syntax outside inference workers. Publish HTML, content hash and matching CSP atomically. Keep same-origin access and authorize inline scripts and styles by hash. Reload a clean idle tab on a new UI revision. Defer reload for drafts and saves in flight. Preserve the existing credential and draft protections. Timestamp-only changes leave tabs alone.

Exercise the normal serving entry point with no flag in a read-only directory, compatible and incompatible versions, malformed metadata, editor rename, partial writes and stale open tabs across engine upgrades. Confirm a rejected mutation leaves YAML and runtime state intact. During a streaming request replace HTML, CSS and JavaScript and verify the new UI appears, drafts survive until acknowledged, tokens continue and engine PID, listener, model generation and YAML revision stay stable. Check that the operator file is byte-identical before and after an engine upgrade.

## Live engine statistics

The authenticated management endpoint `GET /panel/api/stats` returns a versioned, read-only snapshot. Poll a shared summary about once per second while visible. Include engine generation, sequence, measurement window, sample age and collection gaps. Mark stale and unavailable values explicitly. Serve expert details by model generation, layer and bounded page from the same snapshot. Refresh on reconnect. The UI displays throughput, requests, scheduler state, device and link pressure, cache activity, expert placement and logging health as defined in [OPS-02](../modules/recovery-telemetry/README.md#live-statistics-and-disk-logs).

The serving slice implements the engine summary. The route calls the same `ChatEngine::engine_stats` hook that `GET /v1/engine/stats` serves, on the same boot engine and the same publication, so there is no second collector and no internal HTTP hop. The route requires the bearer token and the same exact `Host`, `Origin`, method and framing checks as the status route; an unauthenticated, malformed or non-statistics request never reaches the producer. A valid OPS-02 v1 envelope is forwarded unchanged with `Cache-Control: no-store`, including the `stale` and `unavailable` states and their `null` payloads. An envelope whose `version` is not `1` or whose shape v1 does not describe answers one static `500 unsupported_stats_version` without disclosing it.

The bundled document confirms the credential on the status route and keeps the redacted values it answers — API version, source, persisted revision, effective context, slot cap, state budget and the packaged UI hash — in one compact line that it clears on disconnect and on an authorization refusal. It then polls about once per second while the tab is visible and connected, with at most one request in flight. The token stays in page memory until disconnect, page exit or an authorization refusal, a failed handshake drops it because no polling starts, and a reply that settles after a disconnect, reconnect or hidden tab is ignored. A hidden tab polls nothing and keeps no rows; the same rows are rendered only from a reply that arrived after the tab became visible again. A request that has not answered within three seconds is abandoned: during the handshake that ends the lifetime, so an unconfirmed token is dropped, and while polling it clears the rows and resumes, so a measurement cannot stay on screen as if it were live. It renders the 10 s and 60 s output rates, TTFT and ITL p50/p95 with sample counts, window coverage and partial marking, sample age, readiness (`live`, `count_ready`, `text_ready`), startup queue depth and warmup, scheduler active and queued slots, and the CPU policy, thread count, pinned nodes and CPU IDs. A measured `0` stays a number and an unknown field reads `unknown`. A stale, unavailable or unreachable answer clears the previous rows and names the cause; only the listener's one static `unsupported_stats_version` body renders as incompatible, and any other rejection, including a malformed error body, renders as unavailable. Expert detail by generation, layer and page, device and link pressure, cache activity, placement and logging health remain open, as does live-engine and browser acceptance.

Expose `telemetry.log_dir` and `telemetry.max_log_bytes` through the existing YAML and Panel apply flow. Report effective directory, cap, usage, drops and last writer error. Apply validated changes at a writer boundary. A failed change preserves the previous effective configuration.

## Apply the default output allowance

`wire.default_max_tokens` is the only hot field. It is an integer from 1 to 4096, defaults to 256, and is read once during request decoding. Chat uses it when both `max_tokens` and `max_completion_tokens` are absent; Responses uses it when `max_output_tokens` is absent. Messages still requires `max_tokens`. Explicit limits, count requests, queued requests that were already decoded, and in-flight streams are unchanged. The normal model context check still applies to the selected allowance.

Read `apply_enabled`, `effective["wire.default_max_tokens"]`, `edit_epoch`, and `base_revision` from authenticated status. Send `POST /panel/api/apply` with the same bearer, `Content-Type: application/json`, one decimal `Content-Length` and at most 1 KiB:

```json
{"api":"1.2","edit_epoch":"<from status>","base_revision":"3","default_max_tokens":128}
```

The revision string is the exact YAML `daflash_meta.revision`, including beyond JavaScript's precise integer range. Unknown or duplicate fields and invalid values are `400`. An incompatible UI version is `409 panel_api_mismatch`. A stale base revision, prior boot epoch, missing file or observed external YAML edit is `409 config_conflict`; the active value and external file stay untouched. Reload status for a newer Panel revision; for an external edit, review the file and restart rather than overwriting it from the tab.

One store serializes Panel applies. It validates the replacement, writes a temporary file beside the original, syncs the file and atomically renames it, then publishes the new revision and allowance. An I/O failure preparing or renaming the replacement returns `500 config_write_failed`; it does not publish or replace YAML. A failed final baseline check is a conflict. A successful response contains `outcome` (`applied` or `unchanged`), `base_revision`, `default_max_tokens`, and `durable`. An unchanged request checks the baseline but neither writes nor syncs, so it does not advance the revision and returns `durable:null`. This cannot confirm the durability of an earlier write. If the directory sync fails after rename, `durable:false` means the new value is already active but crash durability is not confirmed. A lost reply does not prove rollback; reconnect to check the result before retrying.

Use an operator-owned configuration file and writable parent on a local filesystem. External edits detected by the exact-byte/identity comparison cause conflict; do not edit concurrently with apply. The final comparison followed by rename is not atomic compare-and-swap against unrelated processes. The Panel does not watch or merge external edits.

The Rust fixtures exercise authenticated apply, stale-tab and external-edit conflicts, no partial publish on write failure, retained in-flight limits and restart from the same YAML; they do not qualify crash recovery or a live browser/model. Settings beyond this field are not editable.

## From Edit to Apply (release target)

1. The Panel reads the active values and revision. Each module declares its supported changes and activation boundary, such as next request or next scheduler iteration. Display unsupported or startup-only settings as read-only with a reason. If a submitted change includes one, return `skipped` for that field. Its active and persisted value stays unchanged. Do not schedule a restart.
2. Submit a patch with its base revision to an operator-authorized management endpoint. Keep browser write access separate from inference credentials and the restricted M1 Chat listener. Validate field names, types, bounds, dependencies and resource budgets against the full candidate configuration. Unknown fields and invalid values are validation errors. Recheck dependencies after omitting skipped fields. Return the affected field path and reason.
3. Serialize writers. A stale revision or an externally changed YAML file causes a conflict and a refresh. Prepare all eligible changes before publication. If any preparation or validation fails, release staged resources and leave the prior revision active and on disk. An all-skipped or unchanged submission performs no write.
4. Write the resulting YAML to a temporary file on the same filesystem, preserve its access restrictions, sync and atomically replace the configured file. Publish the prepared in-memory generation at its declared safe boundary. Serialize status reads and subsequent applies with this transition. Report success only after persistence and activation; on a persistence error surface the failure and reconcile the durable revision before accepting another write. After a crash, startup loads the last complete YAML revision. Repeating a request must not load an adapter twice or accidentally overwrite a newer edit.
5. Return the resulting revision and per-field outcomes (`applied`, `skipped` with reason, or `unchanged`). On failure show the rejected edit and last confirmed revision. After reload, the Panel reads the server's effective state. A saved default applies to future eligible work; an in-flight request keeps its resolved numerical plan.

## Example: add or update a LoRA while serving

Choose a configured adapter artifact, namespace and weight. Prepare the adapter using the existing [profile contract](../modules/profiles/README.md), validating base identity, format, tensor shapes, finite weights and capacity before publishing the namespace. Persist the adapter declaration in the same YAML file. New requests may select the namespace immediately after a successful apply. Existing requests finish with their leased generation. Release a replaced or removed generation after its final consumer finishes. Key reusable numerical state by the resolved adapter identity and weights. A failed load must leave the running aliases, prior YAML and other streams usable.

## Acceptance evidence

- Drive an actual Panel edit during a streaming request. Add a LoRA, select it in a second request, and verify the first stream retains its old plan. Inspect the YAML and restart with that same file. Check namespace, weight and effective values after restart.
- Submit a valid hot setting alongside a known unsupported change. Verify the Panel shows both outcomes and that only the supported change reaches the runtime and disk. Repeat with a candidate whose supported field depends on the skipped change; reject that invalid combination.
- Exercise invalid YAML on startup, failed LoRA preparation, failed file write, concurrent edits from two tabs, a lost response/retry and a crash around atomic replacement. Check complete revisions, no lost updates, no duplicate resource ownership, and no false success. Verify an inference-only client cannot change operator configuration.

This contract remains open until the real Panel, configuration store and live runtime pass these checks together.
