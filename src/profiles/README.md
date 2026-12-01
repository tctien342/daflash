# Initial request policy

**Contracts:** PRO-01 and the lossless-only portion of PRO-05. See the [module contract](../../modules/profiles/README.md).

`CpuChat::prepare` supplies the exact model ID, operator ceiling and lossless route capabilities to `OperatorPolicy::new`. The profile module uses only the standard library and holds the resulting configuration immutably. `CpuChat::start` resolves the normalized model ID and optional total token ceiling, then checks the rendered prompt length plus the output allowance with `ResolvedProfile::check_budget` before submitting a slot. The M1 wire checks quality and the caller passes no override; the resolver also rejects any explicit value other than `lossless`.

Configuration and request failures have distinct typed errors. Resolution has no side effects, does not reserve capacity and does not configure a graph or modify its state. The returned RoPE scale is an eligibility decision, not long-context execution support.

Run `cargo test --offline --locked --lib profiles` for policy fixtures. Their synthetic alias capabilities are not runtime qualification.
