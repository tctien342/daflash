# CUDA packed projections (KER-01)

## QFN routed expert projections

The `q5_down` test target covers these packed expert planes from the pinned
QFN pack. The tests borrow planes from one verified shard snapshot each and
use matching f32 operands captured from that pack. The backend is not wired
into the CPU expert call or serving.

| Projections | Stored dtypes | Inputs → outputs |
|---|---|---|
| Routed gate/up | IQ2_S, IQ3_XXS, IQ4_XS | 2,560 → 640 |
| Routed down | Q2_0, IQ4_NL, Q5_0 | 640 → 2,560 |

On Linux x86-64 the adapter dynamically loads the Driver. The existing
inventory deduplicates eligible SM120 cards by UUID; only approved UUIDs
can get a context. A single owner thread keeps one context, module and
scratch pair per card until shutdown. Each card holds up to six immutable
planes, keyed by dtype and the caller's plane ID, with one upload per plane.
An exact dtype/shape match selects the kernel. Each output accumulates in
stored block/lane order. For a two-card request, the adapter stages
both inputs and enqueues both launches before waiting for either. It returns
results in request order only after both complete and copy back. This allows
independent in-flight work; the test does not measure GPU execution overlap.
Masking a UUID removes it from subsequent requests before staging or launch.
An execution error prevents reuse of that backend; shutdown retires the
contexts before dropping the Driver reference. Normal CPU execution still
uses `kernels::dot_row` and needs no Driver, CUDA toolkit or cubin.

Build the native image into a scratch directory on the NVIDIA guest:

```sh
nvcc --cubin --gpu-architecture=sm_120 --fmad=false --ftz=false \
  src/backends/cuda/expert_matvec.cu -o "$SCRATCH/expert_matvec.cubin"
```

The six-dtype trial also passed `--Werror all-warnings -Wall -Wextra`.

Run the ignored tests only under the [guest GPU lease](../../../docs/nvidia.md),
after live preflight and memory admission (the loader snapshots pinned shard
2, about 46.2 GiB). Limit CUDA visibility to the approved pair. Set
`DAFLASH_Q5_GPU_UUIDS` to the comma-separated physical GPU 0 and GPU 1 UUIDs
in that order, `DAFLASH_Q5_SHARD` to the original shard, `DAFLASH_Q5_CUBIN`
to the scratch image. For the six-dtype check, set `DAFLASH_EXPERT_CASES` to
six comma-separated `layer:expert:path` entries in this order: L0 Q5_0 down,
L0 IQ3_XXS gate, L4 IQ4_XS gate, L7 IQ4_NL down, L8 IQ2_S gate, L8 Q2_0 down.
Each expert is a plane index, not a top-k rank. Use the matching f32le FFN
input for gate or post-SiLU input for down. In the lease-held command:

```sh
cargo test --offline --locked --release --test q5_down \
  qfn_routed_experts_sm120 -- --ignored --exact --nocapture
```

For the Q5_0 residency and mask regression, set `DAFLASH_Q5_CASES` to three
comma-separated `expert:path` pairs from L0 with matching post-SiLU operands:

```sh
cargo test --offline --locked --release --test q5_down \
  qfn_q5_down_sm120 -- --ignored --exact --nocapture
```

Both tests compare every output with the portable CPU dot and report bit
identity or the maximum per-row relative error (limit `1e-6`; a zero
reference requires a zero result). The Q5_0 regression also checks reuse
without reload or reupload, and that masking one UUID leaves the other card
usable with no more submissions on the masked card.

## Layer-0 MoE FFN replay

`qfn_layer0_moe_ffn_sm120` takes the FFN input and the ten already-selected
expert IDs and weights from a CPU trace. On each card it runs the routed
IQ3_XXS gate/up and Q5_0 down, and the shared Q6_K gate/up, Q8_0 down,
and F32 shared-router dot and sigmoid. SiLU·mul and the ordered weighted
sum run on the GPU; intermediate copies are for verification only. This
is not a test of routed top-k selection or whole-model inference.

Set the same `DAFLASH_Q5_SHARD`, `DAFLASH_Q5_CUBIN` and
`DAFLASH_Q5_GPU_UUIDS` as above, and set `DAFLASH_MOE_TRACE` to the DaFlash
layer-0 CPU trace directory. Under the guest lease, run the test by itself
so only one shard snapshot is live:

```sh
cargo test --offline --locked --release --test q5_down \
  qfn_layer0_moe_ffn_sm120 -- --ignored --exact --nocapture
```

The test checks gate rows and the shared-router logit against the CPU
trace, and raw up and isolated down rows against `kernels::dot_row`
(`1e-6` maximum relative error). It checks the activated rows, expert
down outputs, shared-router scale and final weighted sum against the
CPU trace (`1e-5`).

## Layer-0 expert residency and timing

The opt-in residency fixture consumes all twelve layer-0 activations and
ordered routes from a CPU capture. Each expert stays on the card selected
by its ID modulo two, in the physical UUID order supplied by the operator.
A resident hit runs the expert on that card. A miss uses the portable CPU
packed kernels for the current output and can admit all three weight
planes for later use. Each card evicts its least recently used expert
before admitting a new one that would exceed the budget. The shared
expert and the rank-ordered weighted sum run on the CPU in this mixed
replay. Unavailable GPU execution falls back to the same CPU computation.

Each cache's budget is measured free VRAM after its CUDA context, module
and reusable FFN scratch are ready, minus 1 GiB. The fixture reports the
peak charged resident allocations, Driver free-memory samples, actual
packed weight upload bytes, and hits and misses per card. It checks every
replayed FFN output against the CPU on identical inputs, with finite-only
values and a maximum per-row error of `1e-7 + 1e-5 * abs(reference)`. A
separate one-entry-per-card sequence forces eviction and re-admission.

Set `DAFLASH_RESIDENCY_TRACE` to the twelve-token trace directory and set
the same shard, cubin and GPU UUID variables as above. Under the guest
benchmark lease, run:

```sh
cargo test --offline --locked --release --test q5_down \
  qfn_layer0_residency_sm120 -- --ignored --nocapture
```

The timing table is a single FFN at position 0, not model latency. It
reports five synchronized samples and a median for the portable
single-thread CPU and for each GPU with resident weights or with weights
copied from host for that call. The two GPU cases use the same kernels
and stop with the combined output on the host. Context setup, shard
verification, hot preload, and output comparisons are not timed. The
restaged case measures weight copies, not cold CUDA startup. No CPU
graph integration, batching, peer transfers, or overlap is exercised.

## GDN eval on one SM120 (KER-03 / KER-04)

`DAFLASH_GDN_CUBIN` selects the trusted SM120 image for explicit-token eval.
`DAFLASH_GDN_LAYERS=layer0` (default) selects the first GDN layer; `all`
selects the pinned graph's 36 GDN layers. These are temporary development
switches. Runtime must replace them with explicit configuration before
serving. GDN may run with QSA and `--gpu-experts` in a partial-offload eval;
CPU-only remains the default.

One context uploads each enabled layer's original Q6_K or Q8_0 QKV/gate
weights, F32 alpha/beta weights, Q8_0 output weights and F32 constants. The
CUDA projections use the pinned CPU activation formats and lane order.
The GDN matrix and three oldest-first conv taps remain on the card: two
banks per layer, with only the private bank writable during prepare. The
CPU supplies one mixed 2,560-element row and receives one projected row
plus numeric status; neither bank transfers during decode. The graph
publishes QSA, GDN and CPU frontiers after the whole token succeeds. A failed
submission retires the device context, not a CPU retry using stale state.

```sh
nvcc --cubin --gpu-architecture=sm_120 --std=c++17 --fmad=false --ftz=false \
  --prec-div=true --prec-sqrt=true --Werror all-warnings \
  src/backends/cuda/gdn.cu -o "$SCRATCH/gdn.cubin"
```

Under the approved GPU lease, expose exactly one SM120 by UUID. For the
ignored `qfn_gdn_sm120` test set `DAFLASH_GDN_PACK` to the original pack and
`DAFLASH_GDN_ORACLE` to the GCC/F32 `index.tsv`/`acts.f32le` trace directory.
It authenticates the pack and checks p8 projections, recurrence and p9
publication, including an abandoned token and bitwise retry. Set `all`
to run the all-layer check after the layer-0 check passes. State reads and
seeding used by this fixture are not available to eval or serving.

### Composed eval context and teardown

A composed eval uses one context on the first card for QSA, GDN, HC,
head and HC's optional router. Each has its own spans; the context owns
its device allocations. Work remains synchronous at each mixer boundary
and no context is current when control returns to the caller. Experts
keep their own contexts. Configured serving retains private placements.

All mixer leases stay on the eval thread. A failed device operation poisons
the shared context, so peers cannot publish staged state or issue more
work. HC retires router and HC graph executables, streams and pinned spans
before releasing its lease. An unsuccessful drain leaves the pinned DMA
spans allocated. The final mixer lease destroys the context, which retires
its device allocations and modules, then unloads the driver; an unconfirmed
destroy retains the driver library. Explicit close and Drop use the same
once-only teardown.

## Whole-model eval with GPU experts

On Linux x86-64, build the SM120 cubin as above and pass its path in
`DAFLASH_EXPERT_CUBIN`. Use `CUDA_VISIBLE_DEVICES` to select the two cards
in the desired slot order. Under both card leases, run the explicit-token
fixture with the authenticated mmap loader:

```sh
DAFLASH_EXPERT_CUBIN="$SCRATCH/expert_matvec.cubin" \
  daflash eval "$MODEL" --weight-budget-gib 88 --mmap-weights --gpu-experts \
  --tokens "$IDS" --all-logits "$OUTPUT"
```

The CPU selects the routed experts and computes their weights and the
shared-router scale. An eval-owned cache keys the bound pack's experts by
layer and ID. Cache hits run gate/up, SiLU and down on the assigned card;
misses compute that contribution using the existing CPU path and can
admit the weights for later use. Shared experts use the same cache, with
one key per layer. Down rows are gathered on the host and transferred to
one card for the ordered weighted sum; this path uses neither peer copies
nor cross-token batching. If both cards are unavailable during a request,
the CPU also combines the rows. Setup reports an error if no supported
card opens. A failed card does not remove a healthy card from the cache.

The optional eval session reports per-card request, hit, miss, eviction,
transfer and memory counters. The VRAM budget is free memory after setup
less 1 GiB. The CPU-only eval and serving paths do not initialize CUDA.

In tokenwise eval with a shared mixer context, the GPU0 expert cache
takes a lease on that same context. GPU1, grouped prefill, standalone
experts, and configured serving retain their original contexts. The
coordinator serializes submissions and returns with no current context.
Expert staging is drained before release; an unconfirmed DMA quarantines
the staging and poisons the shared lease. The last graph lease owns
context destruction and the remaining device allocations.

`DAFLASH_EXPERT_MISS` ablates the cold rank, routed or shared, because both
use the same cache. The default, `cpu`, keeps that contribution on the CPU
path above while admission prepares a later hit. `device` runs the same
gate/up, SiLU and down on the card that just admitted the triple and returns
that one row, so a cold request pays the upload and one projection instead of
the host arithmetic. The shared expert's sigmoid scale stays on the host in
either mode. Rank order, admission, eviction and the CPU fallback for a
failed card are unchanged: a card that fails is retired and that rank falls
back to the CPU row. Those rows still count as misses and a successful cold
one is also reported in `cold_gpu`, which counts projections and not every
miss, so `hits + misses` remains `requests`. Any other value fails setup. The
ignored `qfn_layer0_residency_sm120` fixture checks cold rows against its CPU
reference in either mode.

## Selected F32 QSA eval

`DAFLASH_QSA_CUBIN` is a temporary, eval-only development seam. Before
GPU QSA reaches serving, Runtime must replace it with explicit configuration.
Unset leaves eval unchanged. Standalone mixer eval requires exactly one
visible SM120 GPU. On Linux x86-64, under that card's lease:

```sh
nvcc --cubin --gpu-architecture=sm_120 --fmad=false --ftz=false \
  src/backends/cuda/qsa_selected_f32.cu -o "$SCRATCH/qsa_selected_f32.cubin"
CUDA_VISIBLE_DEVICES="$LEASED_UUID" DAFLASH_QSA_CUBIN="$SCRATCH/qsa_selected_f32.cubin" \
  DAFLASH_QSA_KERNEL=ordinary taskset -c 16-23 \
  daflash eval "$MODEL" --weight-budget-gib 88 --mmap-weights \
  --tokens "$IDS" --all-logits "$OUTPUT"
```

`DAFLASH_QSA_KERNEL` accepts `ordinary` (default) and `online`. Use a
trusted, matching cubin. CPU still projects, applies Q/K norm and RoPE,
selects complete pools and the causal tail, and applies the context gate and
output projection. Only the selected pre-gate context uses CUDA. Set
`DAFLASH_QSA_LAYERS=all` to enable all twelve pinned QSA layers; the default
`layer3` retains the single-layer fixture. Layers have separate K/V spans
and cursors but use one context and one synchronous workspace.

One eval owns the device K/V arenas and the CPU's selector state. Each
step stages one new K/V cell and synchronously reads the context; it never
reuploads the committed prefix. The append is private until the entire
token, including logits, succeeds. A retry on a healthy context overwrites
only that private cell. Errors terminate the opted-in eval without CPU K/V
fallback; no CPU copy of committed device K/V is kept. The temporary route
does not expose checkpoints or GPU QSA state to serving. Exit counters
report committed length, launches, transfer payloads and device allocation
sizes; scratch excludes the K/V arena and the Driver's own allocations.

The ignored `qfn_layer3_qsa_sm120` lib test runs both presets against an
authenticated real p8/p9 operator capture and synthetic fixtures, including
private-append rollback and long noncontiguous selection. It needs
`DAFLASH_QSA_FIXTURES`, the cubin and one leased card. The reported prepare
medians include staging, launch, synchronization and readback; they are
neither kernel-only nor model throughput measurements.

`qfn_all_qsa_sm120` uses `DAFLASH_QSA_ALL_FIXTURES` with p8/p9 operands for
all twelve layers. It interleaves their appends and verifies that the
collective frontier does not advance until all layers are ready.

## Partial offload with the two-card expert cache

Set the three cubin paths, `DAFLASH_QSA_LAYERS=all`,
`DAFLASH_GDN_LAYERS=all`, and pass `--gpu-experts`. Expose two leased
SM120 UUIDs in explicit order. The first card owns all QSA K/V and GDN
state; both cards serve the existing per-card expert cache. The caches
open after the mixers, so their initial free-memory budgets reflect
fixed state and weights. Token commit checks both mixer frontiers first.
Neither CPU-only eval nor serving changes. CPU retains its expert miss
path and its QSA projections, indexer and gate, along with the embedding,
HC, PLE, normalization, head and routing. This does not enable full
GPU decode or rebalance state between cards.

## Pooled hybrid with full QSA

Add `--cpu-threads N --numa-policy local` after `--gpu-experts` to use the
same placement and shared executor as pooled CPU eval. All host projections
bind to that executor; the coordinator batches routed and shared expert
misses into non-submitting worker jobs and merges their results by rank.
Omitting the pool flags preserves the serial host path of the GPU fixtures.

Build `qsa_full.cu` for SM120 with `--fmad=false --ftz=false --prec-div=true
--prec-sqrt=true`. Set `DAFLASH_QSA_MODE=full` and point
`DAFLASH_QSA_CUBIN` at this image. Keep `DAFLASH_QSA_LAYERS=all` and the
GDN and experts settings above. Q6_K Q/K/V/output, BF16 index projections,
weighted RMS, RoPE, four-token index pool, causal block selection, selected
attention and gate run in one QSA context on the first card. Each layer
has disjoint append-only K/V and index spans; only the uncommitted cell
(and, on completion, its new index pool) can be overwritten. No CPU
copies of this state or intermediate QSA outputs are needed. The shared
workspace settles before reuse and the host publishes after all stages
and logits succeed. CPU still owns HC, PLE, embedding, head and expert
routing, including host fallback. This remains eval-only.

`qfn_full_qsa_sm120` (ignored) takes `DAFLASH_QSA_OPERATOR_PACK` and the
full cubin under a single SM120 lease. It checks same-operand operators
on all twelve real weight sets, abandoned appends at pool/page boundaries,
and exact rankout at the 512/513 cutoff. For per-op attribution, use
`DAFLASH_HYBRID_PROFILE=1` in a separate run; it records coordinator wall
and summed process CPU time (including worker threads) after the first
token. These phase times are not a substitute for uninstrumented decode
timing or CUDA kernel event timing.

With pools, omit `--gpu-experts` to keep expert projections on the CPU
while using CUDA QSA and GDN. This avoids the duplicate work on a cold
cache rank. The two-card path is still available explicitly; set
`DAFLASH_EXPERT_COMBINE=host` to fold the already downloaded expert rows
in original rank order without copying them back to a device.

### HC ingress experiment

Set `DAFLASH_HC_CUBIN` to `hc.cu` built for SM120 with the same floating
point flags as full QSA. The first device keeps the attention and FFN
HC weights for all 48 layers. Each call uploads one four-stream residual
and returns the mixed row and four injection scales; the host still
applies the residual update. HC has no cursor and keeps no token history.
Head HC, the output head, and PLE are unchanged. No change is enabled in
CPU-only eval or serving. `qfn_hc_and_qsa_sm120` compares both ingress
outputs for all 96 stages on fixed operands and reports wall time including
transfers. It also reruns the full QSA operators against the same authenticated
pack.

## Hybrid configuration

`HybridOptions` snapshots the existing QSA, GDN and HC environment settings
and reads the expert image only when explicitly requested. It owns paths,
not Driver handles, allocations or a graph. Eval and other host callers
can pass its borrowed options to `GpuMixerEval::open_hybrid` on the thread
that will own the resulting graph.

## Expert projection, storage and placement

For `DAFLASH_EXPERT_PROJECTION=warp`, point `DAFLASH_EXPERT_CUBIN` at
the image built from `expert_warp.cu` for SM120 with FMA contraction
and FTZ disabled. A warp decodes and multiplies one packed row
cooperatively, but the sum follows the existing block/lane order. The
image also carries the ordered entries, including the existing Q5_0
warp path. Ordered projection remains the default.

For `DAFLASH_EXPERT_PROJECTION=prepared`, build `expert_prepared.cu` with
those same flags and pass the resulting image as `DAFLASH_EXPERT_CUBIN`.
This mode encodes each activation representation once for routed and shared
gate/up, using the CPU encoder. The two prepared projections complete before
host SiLU and down encoding. Both resident and newly admitted rows use the
same prepared entries. The image preserves the raw paths for the other options;
no serving or CPU-only default changes.

Expert caches in CUDA eval fill lazily. New keys prefer the parity card
and spill into the peer's remaining capacity before evicting the local
least recently used key. A hit keeps its original owner. No frequency
profile or preloading is used.

`DAFLASH_EXPERT_STORAGE=arena` reserves fixed expert backing on each
selected device after the mixer's and FFN's fixed workspaces have been
allocated. Setup checks at least 1 GiB of real Driver free memory remains.
A hit or miss does not grow the arena; synchronous eval copies and
completed projections bound when a byte range can be reused. The reports
distinguish the root capacity from packed resident and uploaded bytes and
show the setup-time free sample. This opt-in consumes VRAM at setup even
for short runs. Use it only with exclusive use of the selected devices for
the eval lifetime. The default `slabs` checks live Driver free memory on
each new admission. Neither mode changes CPU-only eval or serving.

### Batched prepared expert experiment

For exclusive CUDA eval, set `DAFLASH_EXPERT_BATCH=1` with prepared
projection, arena backing, and device misses. Build `expert_prepared.cu`
with the same SM120 floating-point flags. An explicitly batched run requires
both batch entry points; without the opt-in the serial prepared image and
CPU defaults remain supported.

Each selected card reserves a bounded pinned transfer workspace before its
arena cap is measured. Gate/up and down are separate launches because the
host still computes SiLU and encodes the down operand. On a mixed wave,
resident gate/up can run while the DMA stream fills fresh cold ranges.
Decode can stage disjoint gate/up and down pieces. The cold gate launch
waits only for its gate/up prefix; the down plane follows on the same DMA
stream and the down launch waits for its separate event. Both bursts cover
the same bytes as the original whole-triple transfer. While servicing one
card's copies the owner can launch the peer's down work if the peer's gate
readback has finished. Grouped prefill still transfers whole triples.
The final readback fence releases both arena and pinned staging ranges.
If a rank needs an
eviction, the prior wave completes before the ordinary LRU path can reuse
its ranges. A failed wave produces no rows from the affected card; the
original CPU fallback fills those slots. The other card is independent.

### Grouped prepared prompt prefill

The eval-only layer-major prompt route can supply up to 512 activations to
one layer. An expert image with both prefill entries uses a bounded per-card
workspace (384 MiB WC weight staging, 11 slots per requested activation with
at least 352 and at most 5,632 slots) allocated before the expert arena. The grouped path leaves an additional 64 MiB per
card outside the arena for deferred Driver bookkeeping during warm-up. An
existing image without either prefill symbol retains the per-token prepared
path. Decode and serving use the unchanged workspace and arena budget.

Admission and eviction still visit the original token/rank order. The
device jobs are grouped by resident expert only afterwards, and results
return to the original slots, including the shared expert last per input.
Within one resident interval the first cold rank supplies the packed triple;
repeat activations reuse that device span. Each v1 descriptor has at most
32 activation slots and each launch at most 704 descriptors. The grouped
kernels process the slots in tiles of eight to limit register usage. Each
slot retains its original accumulation order and output offset. A wide
descriptor can reread its resident weights, but all bands for a cold triple
wait for the same single upload. The IQ3_XXS gate/up entry uses a shared
weight and activation tile for groups of 16–32; the ordered per-slot
multiply and add are unchanged. A staging-full boundary settles before retrying
the same rank. `DAFLASH_PREFILL_BATCH_PRESSURE=1` lets grouped prefill keep a
cold rank in the paired upload wave if the exact LRU victim is not pending and
releasing it would satisfy both the byte cap and contiguous arena fit. With the
switch unset, or if those checks fail, the existing settle-and-project path
remains in use. The CPU produces both Q8 representations, applies SiLU, and
folds weighted outputs in original rank order.

### Long prompt prefill, one upload per key

`GpuExperts::open_cards_long` is the opt-in second shape of that route: one
layer's whole prompt group is resolved before any weight moves, so
`project_prefill_long` can bucket every route slot by expert and upload each
key once. Each card opens two bounded windows instead of the stock 384 MiB
workspace (at most 5,632 prepared slots and 96 MiB of write-combined staging
each), and no stock batch is allocated in that session. A key belongs to one
card, its slots keep their original `(row, rank)` order, and a key wider than
one 32-slot subgroup keeps one device range across all of its subgroups. The
schedule issues window `w+1` on the other window before it collects window `w`,
so the next window's weight DMA and gate wave overlap the current window's
down compute; the down launch and its collection are separate calls, so both
cards submit before either waits. A refused key, a closed card or a failed
window settles both windows of both cards and returns no row of that layer: the
long path has no partial layer and no CPU retry. Admission stays in the
resident cache, which reserves a whole key before its window opens. In the
eval-only long route it releases the range after that window's outputs are copied.
Off-by-default
`DAFLASH_M24_PAR_PACK=1` fills one window's write-combined staging from up to
three scoped CPU helpers that own disjoint spans and see no context, arena or
lane; the owner thread still issues every enqueue, and the pieces are drained
and the helpers joined before the call returns, error or not. Unset or `0` is the
serial owner pack; any other value refuses the session. Reports:

```text
gpu_prefill_pack card=<i> helpers=<n>
gpu_prefill_long card=<i> windows=2 slots=<n> bytes=<n>
gpu_prefill_long layer=<l> keys=<n> unique_bytes=<n> windows=<n> subgroups=<n> requests=<n> overlapped=<n>
```

### Prompt handoff to tokenwise decode

`GpuExperts::promote_experts` runs once, at the settled prompt boundary. A card
whose batch was opened with the grouped layout first fences both of its streams
— the record is queued on the upload stream after every split down copy and the
compute stream waits for it — and frees the whole grouped workspace: the 384 MiB
write-combined weight staging, the pinned descriptor, activation and readback
window, the wide device spans, and the two streams and two events. Only a
settled workspace may be released; a card with a pending wave or an unconfirmed
fence keeps its workspace, puts it back, and retires through the existing
quarantine path instead of freeing memory a DMA may still write.

The card then opens the stock prepared batch pair — v2 when the image carries
both of its symbols, else the original v1 pair — so the first decode token runs
the decode kernels instead of the grouped ones with a single-slot descriptor.
Admission, the arena cap, the resident LRU and every counter are untouched, so
experts admitted during the prompt keep serving; only the workspace and the
launch geometry change. Each promotion prints
`gpu_expert_promote card=<n> released_pinned_bytes=<n> released_device_bytes=<n>
kept_pinned_bytes=<n> kept_device_bytes=<n>` after the card's setup line, so the
net bytes a handoff gave back are readable beside the staged bytes its grouped
workspace was sized for.

The configured layer-major handoff instead keeps the settled prompt triples
in each card's existing arena. It holds back the staging bound for two
unsettled windows and retains the most recent completed keys that fit, using
their last original token, layer and rank rather than upload order. A
contiguous-space shortage may evict only the oldest settled key; unpublished
reservations are never victims. After prompt readback, both long workspaces on
each card must pass the same two-stream fence before either is freed. The stock
decode workspace opens in that context without opening another arena. Only
after both cards promote do retained keys become decode hits in their original
LRU order. A failed promotion returns no decode session.
`gpu_expert_long_promote` reports seed keys, bytes, cap, evictions and workspace
sizes per card.

## Q8_0 packed row compile-only candidate

`q8_0_matvec.cu` implements one contiguous GGUF Q8_0 dot product in packed
block/lane order. It reads the little-endian binary16 scale and signed
quants in place; no unpacked weight buffer is allocated. It is an isolated
CUDA C++ source asset, not a kernel registry entry, optimized matvec, or
runtime feature. Cargo does not run a GPU compiler or link this file.

The versioned entry `daflash_q8_0_dot_v1` expects one block with one thread.
A future caller must supply a positive count of full Q8_0 blocks fitting
`unsigned int`, a checked weight span of 34 bytes/block, an aligned f32
activation span of 32 values/block, and an aligned f32 output. These spans
must not overlap and must remain live through completion. The single
thread writes one output after the final block; there is no launch,
allocation, validation, or completion owner in this slice.

From the repository root, with `SCRATCH` set to an existing writable
scratch directory, emit device LLVM IR (no installation or device needed):

```sh
clang++ -cc1 -triple nvptx64-nvidia-cuda -target-cpu sm_70 -fcuda-is-device \
  -std=c++17 -ffp-contract=off -Werror -emit-llvm -x cuda \
  src/backends/cuda/q8_0_matvec.cu -o "$SCRATCH/q8_0_matvec.ll"
grep -E 'target triple = "nvptx64-nvidia-cuda"|ptx_kernel.*@daflash_q8_0_dot_v1' \
  "$SCRATCH/q8_0_matvec.ll"
```

Apple Clang 21 on Darwin arm64 produced NVPTX-target LLVM IR with the
`ptx_kernel` entry. Replacing `-emit-llvm` with `-S` and selecting a
`.ptx` output failed because the installed compiler has no NVPTX code
generator; `nvcc` was unavailable. The IR is not loadable PTX or a
device binary. Native compilation, launch and numerical comparison against
the CPU row fixture remain open. Nothing in the inventory claims that this
asset can be submitted.
