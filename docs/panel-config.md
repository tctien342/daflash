# Web Panel configuration and hot apply

**API-07 · Release target.** An operator can inspect every engine setting in the DaFlash Web Panel and change any setting the running engine can safely apply. Startup and the Panel share one operator-selected YAML file (default `daflash.yaml`) and one typed configuration schema. The runtime publishes the active revision and each setting's effective value, mutability and reason when unavailable. Defaults may be omitted from YAML. Keep request-specific overrides, secret values, session data and transient autotuner measurements out of the Panel's persisted defaults. Preserve secret references and unrelated settings when saving.

## Built-in Panel and optional HTML override

By default the management listener serves the self-contained HTML packaged with the running binary. Starting the engine creates no Panel file. The optional serve flag `--panel-override <path>` selects a trusted operator-owned HTML file with inline styles and scripts. Resolve a relative path against the process working directory at startup. The engine only reads this file. Report the active source (built-in or override), API version, UI content revision and last load error in management diagnostics.

### Panel API compatibility

Both the built-in HTML and every override declare their required management API using exactly one tag such as `<meta name="daflash-panel-api" content="1.0">`. Major versions cover breaking changes to routes, schemas or semantics. Minor versions add compatible features. Accept a declared major that the server implements and a required minor at or below the supported minor for that major. Keep the engine release, API version, HTML content hash and YAML revision independent. Build the default HTML and the server's supported-version declaration from the same release contract. Publish a changelog with API changes and migration instructions.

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

Expose `telemetry.log_dir` and `telemetry.max_log_bytes` through the existing YAML and Panel apply flow. Report effective directory, cap, usage, drops and last writer error. Apply validated changes at a writer boundary. A failed change preserves the previous effective configuration.

## From Edit to Apply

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
