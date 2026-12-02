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
