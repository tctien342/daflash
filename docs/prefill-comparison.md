# Conditional offline comparison, protocol `daflash-t13-v2`

**Entry point:** [`tools/compare_only.py`](../tools/compare_only.py). There is no legacy alias.
The pinned CLI help refers to this protocol by its original filename, `PROTOCOL.md`.

Scope: [BEN-01/BEN-02](benchmark.md) (one comparison per decision, frozen trial identity) and
[SCH-06](../modules/scheduler/README.md) (bounded resources, drain and a stable fallback) as they apply to **offline comparison of declared
configuration profiles** on matched receipts. This document does not describe, authorize or
predict any measurement. BEN-03/BEN-04 ledger operations are out of scope.

## Decision this tool is allowed to support

> During the frozen stratum, did the declared configuration differences produce differences
> in committed tokens inside the window, drain time or per-request latency, beyond the frozen
> floors and slack?

The answer is descriptive and conditional. The tool is **not** a selector, a certifier, an
authorization or a provenance check. No bundle, flag, caller digest or label can make it emit
a default, winner, ranking, recommendation or numerical policy value. It never suggests `Q`,
`W`, `S`, `Bq` or `Tq` values, and the same receipt set always yields the same report.

## What changed from `daflash-t13-v1`

The #14 review found that v1 accepted a self-asserted qualification label as authority and
admitted a claim recorded exactly at the deadline. Both behaviors were removed.

| Finding (#14 case) | v1 behaviour | v2 rule |
| --- | --- | --- |
| `self-asserted-qualification` | exit 0, `decision: select`, `profile` | qualification is not an input to this tool; the flag is refused, and no comparison yields a profile |
| `claim-exactly-at-Tq` | exit 0, `select` (8 - 4 = 4 < Tq) | `claim < ingress + Tq` strictly; the enqueue delta is never used |
| `peak Q = 0` with a Q contrast | conclusions from a declared peak | a positive-Q arm needs an observed pending waiter; a declared peak must equal observed occupancy |
| `slow-request-refused` / `-deleted` | accepted as data to interpret | refusal is a visible gate failure; removal is a structure error |
| any accepted bundle | structural `true` checks + label decided the verdict | self-declared booleans are cross-checks only; conclusions rest on per-request timestamps |

The JSON input schema is unchanged. The protocol string is now `daflash-t13-v2`, and
`--qualification` is removed: it is accepted syntactically only so that passing it fails closed
with an explicit reason (exit 2), instead of silently looking like a verified run.

## One event model

Every offered request becomes one normalized record, built in the same pass as the structural
gates:

```text
request, ingress(ready_ns), enqueue(queued_ns|None), claim(admitted_ns|None), end(claim|terminal)
```

Everything below derives from that record. There are no per-case exceptions:

| Observation | Derivation |
| --- | --- |
| occupancy | peak of half-open `[enqueue, end)` intervals |
| contention | occupancy of at least two simultaneously pending requests |
| admission order | each successful claim compared with older queued entries still pending |

Occupancy is an interval property, not an ordering property. Two claims at the same instant do
not establish which came first, and JSON map order or request-ID order is never used as a
substitute for a trusted sequence.

### Half-open intervals and ties

An interval is `[enqueue, end)`: the enqueue instant is inside it, the claim or terminal instant
is outside. At an equal timestamp, ends are applied before starts, so `[4,7)` and `[7,8)` peak at
one, not two. A declared `peak.Q` must match this occupancy; a mismatch is a gate failure, so a
self-declared peak can only invalidate a run, never support a conclusion.

### Order observations

Order is observed from every successful claim, including a claim with `queued_ns = null` (a
direct claim). For a claim at `t`:

- **violated** – an older request had enqueued before `t` and its `[enqueue, end)` still covers
  `t`. It was definitely waiting, so a younger claim ahead of it is a bypass. This also covers an
  older entry that later expires without claiming: expiry is an outcome, not permission to
  overtake.
- **unknown** – the older entry enqueued exactly at `t` and was still pending, or the older entry
  claimed at exactly `t` while the two pending intervals overlapped. Without a trusted sequence
  the order is not recoverable, so neither consistency nor a violation is reported.
- **consistent evidence** – two requests whose pending intervals overlap, both claimed, and the
  earlier ingress claimed strictly first.
- **vacuous** – no claim had an older pending entry and no overlapping claimed pair exists. No
  FIFO claim is made.

A violation is a gate failure (exit 1). `unknown` is absent evidence, not a failure, and is
reported as such in `witness.queue.admission_order`. No field ever asserts turn or prefill FIFO
ordering: `attribution.turn` stays `not-available` while the bundle carries no per-grant
identity.

## Invocation and input contract

Run from the repository root with Python 3.10 or newer:

```sh
python3 -B tools/compare_only.py PLAN.json BUNDLE.json \
  --plan-sha256 "$PLAN_SHA" --bundle-sha256 "$BUNDLE_SHA"
python3 -B -m unittest discover -s tools -p 'test_compare_only.py' -v
```

The CLI reads `PLAN.json` and `BUNDLE.json` with two caller-supplied file-byte SHA-256 pins,
exactly as in v1. It writes a report to stdout. Exit 0 means only that a conditional comparison
was reported. The [synthetic harness](../tools/independent_cases_compare_only.py) writes a
`cases/` directory beside itself; run it with a copy of the checker in a disposable directory,
not an evidence directory.

All timestamps are integer nanoseconds on one monotonic clock with the same origin as the
offered schedule.

Phase timestamps per request, all optional except where noted:

| Field | Meaning |
| --- | --- |
| `accepted_ns` | Transport acceptance (connection or equivalent). Never used as an order key. |
| `ready_ns` | **Validated-ready ingress.** The first serialized offer of a complete, validated, context-checked, live request; this assigns the FIFO position. Required whenever a claim or a pending entry is recorded. |
| `queued_ns` | Pending-enqueue instant for an unadmitted request. Present only for a profile with `Q > 0`. |
| `admitted_ns` | Successful slot claim. |
| `content_ns` | First user-visible content, used only for the paired content-wait guard. |

Requirements (violations are structural, exit 2): `at_ns <= accepted <= ready <= queued <
admitted <= terminal <= settled <= D_ns`; `queued_ns` only with `Q > 0`; a claim only after
validated ingress; and every number a timestamp, not a duration or a summary. A producer whose
clock cannot distinguish enqueue from claim must omit `queued_ns` (an immediately admitted
request records no pending entry): an indistinguishable tie is reported as insufficient clock
resolution and is not used as evidence of waiting, occupancy or order. This is separate from the
strict admission deadline.

`peak` and `end` counters must use the exact limit keys. A `peak` above a frozen limit, a
non-zero `end`, a saturation stratum that did not exercise `W`/`S`, or a settled time past
`D_ns` is a gate failure (exit 1).

## Checks, and the evidence each one rests on

Evidence classes, reported in `evidence_classes`:

- **structural** – plan/bundle shape, manifest key equality, caller digests, offered coverage,
  phase ordering, quota upper bounds.
- **observed** – per-request ingress, enqueue and claim timestamps; commit and terminal
  timestamps; expectation, usage and finish matches; pending overlap and admission order
  computed from those timestamps.
- **asserted only** – `checks`, `invariants`, `peak`/`end` counters, the `kind` label and
  `qualification_sha256`. A `false` blocks the run; a `true` never becomes evidence, and a
  declared peak can only cause a failure, never unlock a conclusion.

### Admission deadline (SCH-06, bounded wait)

For every request with a pending entry:

```text
deadline = ready_ns + Tq            # checked
claimed  : admitted_ns < deadline   # strictly before; equality is a failure
expired  : terminal_ns >= deadline  # earlier expiry is a gate failure (exit 1)
```

Queuing and wake-to-claim are inside `Tq`; reading, rendering and preflight are not, because
they precede `ready_ns`. `queued_ns` is never used to derive the deadline.

### Queue witness and attribution

`witness.queue` is computed from the event model, not from a declared counter:

- `pending_waiters` – requests with a pending entry.
- `max_pending_overlap` – peak concurrency of half-open `[enqueue, end)` intervals; adjacent
  intervals at a shared instant do not overlap.
- `contested` – at least two requests were pending at the same instant. This is overlap
  evidence only and says nothing about which claimed first.
- `declared_peak_q_agrees` – `peak.Q` must equal `max_pending_overlap`. A disagreement is a
  gate failure, so a self-declared peak can only invalidate, never establish, a queue event.
- `admission_order` – `vacuous`, `consistent`, `unknown` or `violated`, as defined above.
  `admission_order_ordered_pairs` counts the overlapping claimed pairs that establish an order;
  `admission_order_unknown` lists the tied instants that cannot be resolved.

A comparison reports `attribution.queue: witnessed` only if every positive-Q arm in every block
has at least one observed waiter; for a `Q`-axis plan the absence of such a waiter makes the
verdict `inconclusive` ("positive Q not exercised"). No queue benefit is ever credited from
`peak.Q = 0`, aggregate counters or a self-declared witness.

`attribution.turn` is always `not-available`: the bundle carries no per-grant prefill ticket
timestamps, so this tool makes no prefill turn/FIFO claim and does not invent a facility to
observe one. A waiter has no eligibility and cannot produce such a witness.

### Window, floors and boundary

A committed token counts inside the window iff `t < H`; `t == H` is outside. The reported
bounds are `window_lower` (`t + boundary < H`) and `window_upper` (`t - boundary < H`).
With `boundary_ns = 0` all three counts are equal; a token exactly at `H - boundary` is excluded
from the lower bound. Window gain requires both frozen floors: at least `min_gain_tokens` and
strictly more than `min_gain_bps` basis points. The drain guard uses `min_gain_bps` as its
relative allowance on time through settlement. `jitter_ns` supplies the per-metric slack for
first commit, terminal, per-token gaps and first content.

### Pairwise relations (no ordering, no preference)

| Relation | Meaning |
| --- | --- |
| `a_materially_higher` / `b_materially_higher` | window-token gain past both floors and no regression beyond the slack |
| `a_materially_lower` / `b_materially_lower` | no window-token gain, one arm no worse anywhere and the other worse somewhere beyond the slack |
| `equivalent_within_bounds` | no gain and no regression beyond the slack |
| `mixed_tradeoff` | a window-token gain paid for with a latency or drain regression |
| `inconsistent` | the relation differs between blocks |

Pairs are unordered and each is reported once with its relation per block. No relation names a
preferred arm, and no total ordering is computed.

## Verdicts and exit codes

| Exit | `verdict` | Meaning |
| --- | --- | --- |
| 0 | `conditional` | Structure and observed checks pass, every pair is uniform across blocks, and at least one material difference was observed. The report lists conditional differences only. |
| 1 | `inconclusive` | Fail-closed: a gate failure (loss, refusal, expiry, cancelled, oracle/usage, SLO, quota/drain, deadline, occupancy, order); an incomparable tradeoff or block-dependent difference; no material difference within the declared bounds; an unexercised positive-Q contrast; or a `synthetic` label. |
| 2 | `invalid` | Structure: unreadable or mismatched digests, wrong fields, missing/extra/reordered blocks, missing or extra offered request IDs, unmatched manifest or key, duplicate raw receipt, malformed or inverted phase timestamps, a duration where a timestamp belongs, or a supplied `--qualification` artifact. |

Exit 0 is a statement about the data only. It does not mean qualified, measured, safe,
authorized, selected or default. Consumers must not map any report field to a default, and any
integration that reads only the exit status must be changed before use: `0` here means "a
conditional report exists", nothing more. The protocol bump alone does not protect such a
caller.

## Metamorphic properties pinned by the tests

1. No output, for any accepted input, contains a machine-readable selection key (`decision`,
   `select`, `winner`, `default`, `recommendation`, `best`, `preferred`, `profile`, `ranking`).
2. A rehashed, self-consistent target claim (all digests recomputed, plausible qualification
   pin) still yields at most `conditional`, with `qualification_state` stating the artifact was
   not loaded or verified.
3. Removing an offered request ID is `invalid`; refusing it is a visible gate failure and is
   never an opportunity to reroll a slower row.
4. A claim while an older request is still pending is a violation even when that older request
   later expires without claiming, a younger direct claim (`queued_ns = null`) is checked the
   same way, and a single waiter yields no order claim at all.
5. Occupancy and order are independent: `[4,7)` and `[7,8)` peak at one, and tied claim instants
   report `unknown` rather than `consistent` or `violated`. Reversing the JSON row order leaves
   the report bytes unchanged.
6. Boundary cases are exact: `claim = ingress + Tq - 1` is admitted, `claim = ingress + Tq` and
   beyond are rejected; a token at `H` is outside the window, a token at `H - 1` inside it.
7. A valid control (comparable W contrast, no queue, no loss) returns `conditional` with
   observed differences, so a blanket refusal for every case cannot pass the suite.

## External evidence this tool does not check

A `conditional` report is usable only together with, and separately from:

1. Target qualification: original-pack G1 and authorized G2 on the exact engine, model and
   route, with independent oracle evidence.
2. Provenance of the raw receipts and the offered/received artifacts behind the caller pins.
3. Operator authorization, host lease and benchmark ledger reservation for any real run, and a
   reviewer who confirms the frozen plan before comparative data was viewed.

`qualification_sha256` is echoed from the plan. It is a declared reference, not a grant. Nothing
in this tool reads, verifies, signs or trusts it, and the design deliberately contains no trust
anchor, signature or certification feature in this slice.

## Limitations

- Caller-supplied digests bind file bytes only; provenance, authenticity and the existence of a
  raw receipt are outside this tool.
- Self-declared validity/invariant booleans, counters and the `kind` label are fail-closed
  cross-checks, not observations.
- Queue conclusions require per-request timestamps; aggregate counters give no attribution, and
  the declared peak must agree with observed occupancy.
- No turn/prefill witness exists in this schema, so no W-turn or prefill-FIFO conclusion is
  available. A contested admission decision proves ordering only for admission waiters.
- A fully self-consistent fabrication can still read `conditional`. That is why the report
  carries no default and why provenance review stays external.
- The checker does not collect data, open sockets, read a model, or touch a ledger, host or
  service. It is not a benchmark harness.
