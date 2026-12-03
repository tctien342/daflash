# Mini-tools, vision and audio

The serving layer owns the tool registry and schemas, private-call parser, result journal, vision processor and projector leases, and image embedding cache. It takes a rendered item or a complete private call assembled from **committed** tokens. It returns tool results in the correct template with a continuation prefix, vectors with media positions, or an item-scoped error. CPU and helper GPU work draw on scheduler budgets. A slot waiting for a tool releases its compute turn.

| ID | Contract |
| --- | --- |
| AUX-01 | During thinking, advertise engine_mini_batch in the template when automatic tool choice is eligible. Preserve explicit client tool choice, structured output and the client's tool namespace. Parse only grammatically valid private frames, including across chunk boundaries. Examples in code or text and draft tokens cannot trigger a tool. Allow up to 8 items per batch and preserve their order and dependencies. |
| AUX-02 | The calculator supports exact integers and rational numbers, arithmetic operators, parentheses, gcd/lcm/comb/perm. Limit an expression to 2048 characters, 256 AST nodes, depth 64 and 4096-bit numerators and denominators. Estimate cost before exponentiation or combinatorics. Expressions may reference only earlier successful numeric result IDs. Division by zero fails locally and dependent items report a missing value. For example, comb(20,3) = 1140 and dividing that result by 4 gives 285. |
| AUX-03 | datetime uses IANA time zones. Bound regex by input size, cost and deadline. Automatic helpers include runtime_status, scratchpad_put/get, set_reasoning_effort and set_temperature, subject to capabilities. Version the scratchpad per session scope, keep temperature request-local, and journal the boundary at which each effort change takes effect. |
| AUX-04 | The journal records request/session scope, generation, call ID, argument digest and pending/completed/uncertain state. Write the result before continuation. After recovery, reuse the original record for the same logical call and link it to the new generation. Never automatically retry a tool with an uncertain side effect. Reuse the exact recorded datetime result. Drain decode before appending the templated tool response. Provider SSE exposes only client tools. |
| AUX-05 | Load the vision projector and processor on demand and schedule CPU or helper use. The cache key includes the media digest, preprocessing parameters, projector revision, pixel/token cap and relevant template or position information. Enforce sharing scope. A valid cache hit reuses the image embedding and skips encoding. Select a cutoff against a tested budget. Basalt's current serving configuration is a reference and DaFlash declares its own effective limits. Optional speech-to-text uses a CPU service with a deadline, cancellation and independent capability status. |

**AUX-05 · CPU vision isolation.** Keep one dedicated vision pool separate from
CPU decode. Configure its thread count and physical core set together. On the
reference guest, the default set is cores 24–29; do not use decode-pool cores or
SMT siblings, and choose a NUMA node with spare memory bandwidth. Pin each worker
and use Linux `SCHED_BATCH` or a lower nice priority. Bound waiting jobs and run
one encode per pool at a time. Reserve the vision threads, decoded RGB bytes,
projector residency and peak encode scratch separately from decode. Reject or
defer work that cannot fit this budget. Cancel between blocks and do not publish
partial embeddings. The CPU pool
provides affinity, a bounded queue and cancellation. Opt-in Chat and Messages
use bounded inline PNG and a fresh CPU text session. Messages token counting
uses the same plan without running the projector. See the
[vision encoder notes](../../src/vision/README.md) for formats and limits. The
current projector reader validates layout, not the release digest. Its revision
in the cache key is an operator assertion: reuse across opens requires the exact
release bytes.

**AUX-05 · warm token cap.** The encoder carries no timing model of its own;
`src/vision/budget.rs` turns a caller-supplied warm service latency budget and a
host cost table into the image token cap of one request. The caller supplies the
budget, the floor, and the table it measured on the host that will serve the
request. Each tier pairs an image token cap with the conservative observed cost
of one warm encode at that cap. Selection returns the largest measured cap that
is at least the floor and no more expensive than the budget. It does not
extrapolate: a cap no measured tier covers is not offered, a budget below every
eligible tier yields none, and a table is usable only when its caps are positive
and increasing, its costs stay monotonic, and its qualification — worker count
and ordered list of pinned cores — matches the team that will run the encode.
Timings from another worker count or placement do not transfer. The arithmetic covers one
encode at a time; queue waiting, projector startup and decode interference are
the caller's to exclude from the budget. A table is one build's series: every
rung comes from the same encoder binary and measurement run, and the API cannot
detect a table that mixes them, so the caller certifies what it supplies.

The M2 samples of the reference guest are a worked example, not a blessed M3
table or a production guarantee: six workers pinned to cores 24-29, warm
projector and page cache, one encode at a time, conservative observed maxima of
2.706 s at 64 tokens, 3.600 s at 88 (the worse of the paired A/B maxima),
9.955 s at 256 and 68.554 s at 1024. A 3 s budget selects 64 tokens. Later M3
samples from a clean build on the same team support a separate two-tier table:
1.384 s at 64 and 1.976 s at 88, rounding the observed maxima up to the
millisecond. That table selects 88 under 3 s for the measured geometry.
Neither table qualifies every input size or aspect ratio. Do not mix rows
from different builds. The 4096-token workload is outside CPU qualification
and is not a budget tier; it belongs to a future GPU encoder.

The vision unit tests cover malformed tables, the inclusive tier boundary,
budgets below the first tier and above the last, the configured floor, a
single-tier table, and mismatched worker counts or placement.

### Private mini-tools on Chat Completions

The development CPU route is off by default. Set `DAFLASH_MINI_TOOL_JOURNAL_DIR`
for the serving process to opt in. The directory must already exist, be local
and be writable only by the operator running the process. This environment
variable is a temporary development setting; a production CLI/YAML setting
belongs to Runtime. Retain or prune the journal directory under operator control
while no process owns it.

Only plain Chat Completions requests without client tools advertise
`engine_mini_batch`. Explicit client tool choices and tool history keep their
client tool path, even if a client function has that same name. Messages,
Responses, and structured output do not opt in. The private function takes one
`items` array of one to eight `{id, tool, arguments}` objects. Item IDs are
positive integers unique within the request. `calculator` takes `expression`,
`datetime` takes `zone`, and `regex` takes `pattern` and `text`. Scratchpad,
sampling settings and runtime status are not enabled on this route.

Only committed frame markers emitted during thinking start a batch. In the
answer, call delimiters and their contents are ordinary text: they do not run
or write to the journal. Tool execution takes place after the closing marker's CPU step retires. The engine
writes the outcome before feeding a tool response and a new thinking prefix
back into the same live slot. Private frame and continuation tokens use a
separate physical context reservation and never become client deltas or billed
completion tokens. Cancellation stops continuation; it does not erase an
already stored outcome. Reopening the journal with a trusted engine-issued
scope and later generation can reuse that outcome. A fresh HTTP request gets a
new identity and is not recovery; there is no HTTP resume or crash-time decode
recovery.

**Acceptance.** Test dependent batches, oversized regexes and expressions, DST and time zones, client tool name collisions, code samples and cancellation or replay before and after journal writes. Check that private frames never leak into SSE. A Responses client must see the calculated answer and a subsequent client tool call. Two images with identical dimensions and different content must have different keys. Changing the cap or projector must invalidate the corresponding cache. Run vision alongside decode and verify that encoder failure affects only dependent requests.
