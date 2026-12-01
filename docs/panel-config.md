# Web Panel configuration and hot apply

**API-07 · Release target.** An operator can inspect every engine setting in the DaFlash Web Panel and change any setting the running engine can safely apply. Startup and the Panel share one operator-selected YAML file (default `daflash.yaml`) and one typed configuration schema. The runtime publishes the active revision and each setting's effective value, mutability and reason when unavailable. Defaults may be omitted from YAML. Keep request-specific overrides, secret values, session data and transient autotuner measurements out of the Panel's persisted defaults. Preserve secret references and unrelated settings when saving.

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
