# Initial request policy

**Contracts:** PRO-01, the lossless-only portion of PRO-05, and PRO-07 selector resolution. See the [module contract](../../modules/profiles/README.md).

`CpuChat::prepare` supplies the exact model ID, operator ceiling and lossless route capabilities to `OperatorPolicy::new`. The profile module uses only the standard library and holds the resulting configuration immutably. `CpuChat::start` resolves the normalized model ID, the named quality and the optional total token ceiling, then checks the rendered prompt length plus the output allowance with `ResolvedProfile::check_budget` before submitting a slot. The binding normalizes `X-Engine-Quality` and passes the named value into that same single resolution pass; the resolver still rejects any explicit value other than `lossless`, because this route serves no other mode.

Configuration and request failures have distinct typed errors. A resolution failure reaches the binding as the typed `ProfileError` inside `StartError::Profile`, so the map from variant to status stays in the binding instead of being re-derived from a message. Resolution has no side effects, does not reserve capacity and does not configure a graph or modify its state. The returned RoPE scale is an eligibility decision, not long-context execution support. The same preflight pass carries the request's absolute ingress deadline, which is checked before resolution and again before state is reserved.

`OperatorPolicy::resolve_looped` resolves the base context first, then tests the
selector against the immutable `LoopedAdapterPolicy`. Success adds a copyable
`LoopedPlan` with digest and pass count to `ResolvedProfile`; plain IDs have
no adapter plan. A `LoopedError` distinguishes base profile failure, unknown
adapter, malformed selector, range and qualification. This resolves metadata
only: it does not open, validate or run the adapter file.

Run `cargo test --offline --locked --lib profiles` for policy fixtures. Their synthetic alias capabilities are not runtime qualification.
