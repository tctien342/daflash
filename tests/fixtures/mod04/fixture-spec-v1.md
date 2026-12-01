# MOD-04 synthetic attention + routed experts fixture, version 1

**Owner and scope.** This preregistration defines byte inputs and fixture
semantics for MOD-04, LOD-02 and the revision isolation required by MOD-04.
`operands-v1.json` is the machine-readable source of metadata and weights.
This is an invented development family (`daflash_mod04_moe`), not QFN,
Qwen 4 or evidence for any named model. It specifies no Rust interface,
checkpoint wire format, cache key serialization, reference outputs or service
routing. Initial review is by the model owner and independent oracle owner.
A failed witness is a failed v1 witness; change the version and preregister
again before collecting comparisons, rather than adjusting v1 retrospectively.

## GGUF and validation

One little-endian unsplit GGUF v3 file per revision; no split keys. Use literal
magic `GGUF`, then version u32, tensor count u64 and metadata count u64. Emit
metadata records and tensor descriptors in JSON array order. Metadata records
are a UTF-8 length-prefixed key (u64 byte count, no NUL), u32 type and payload.
Types are u32 (4), i32 (5), f32 (6), bool (7, one byte), string (8, same
encoding as key), arrays (9, u32 element type and u64 element count before
payload). Tensor descriptors contain the name string, rank u32, extents u64,
GGML type u32 (F32 is 0) and data-relative offset u64. Zero-pad the entire
header to 32-byte alignment, and align each payload start to 32 bytes relative
to that data origin with zero padding. Do not pad EOF after the last tensor.
All weights are F32 little-endian, including exact `+0` for zero operands.

The JSON is ordered: `metadata` entries are `[key, type, value]` and
`tensors_a` entries are `[name, dtype, ggml_dims, nested_values]`. For tensor
rows dimensions are `[input, output]`; nested values are `[output][input]`.
Packed experts are `[input, output, expert]` GGML order and nested values
`[expert][output][input]`; flatten nested values outermost-first. For the
embedding and head, `output` is the token ID. `revision_b_patches` entries
are `[tensor_name, nested_indexes, required_A_scalar, replacement_B_scalar]`;
copy revision A and apply both patches. A/B differ only in two F32 words,
not in metadata, vocabulary/template, layout, names or expert IDs. The V
patch affects the BOS token here, but not either supported raw text token or
the assistant marker. The other patch is in logical expert 0, which is reused
across the revisions. A/B are labels; identity is the trusted exact length and
SHA-256 of the file (or a revision fingerprint derived from that manifest),
not labels, architecture, display name, pathname or expert number alone.

The declarations in JSON select the only v1 geometry, graph, position policy,
router and activation of this fixture. The listed positive tensor inventory is
exhaustive. No alternative schema/ops/dtypes are implied by a file parsing.
The loader owns byte identity and checked ranges. The model owner owns
architecture selection and semantic schema checks; a checked index alone
is not executable or ready. GGUF raw metadata types are pinned as input bytes;
the current loader index preserves signedness but not every integer width.

## Tokenization, template and output classes

ASCII only. Exactly one nonempty user text turn consisting of bytes `a` and
`b`; no spaces, substitutions, normalization or injected user control tokens.
Raw text encoding maps `a -> 1`, `b -> 2`; it adds nothing. The literal
`tokenizer.chat_template` is a fixture grammar, not a Jinja program: replace
`{{user}}` with validated literal user bytes, then emit IDs for the whole
`<bos>` marker (0), user bytes, and whole `<asst>` marker (3), in that order.
For example `aba` renders exact bytes `<bos>aba<asst>` and IDs `[0,1,2,1,3]`.
There is no EOS at render time. `bba` renders `<bos>bba<asst>` / `[0,2,2,1,3]`.
No system turn, history, alternate templates, tools, thinking or media.

Compare all five logits in ID order, including those for reserved IDs. Greedy
selects the greatest eligible logit for IDs 1, 2 and 4 only, breaking exact
score ties toward lower ID. IDs 1 and 2 emit their single ASCII byte and are
consumed at their next position if another model step is required. ID 4
(`<eos>`) stops without emitting bytes or being consumed as a model operand.
IDs 0 and 3 are structural and are never sampled. Explicit graph-step inputs
may use 0–3 in the prescribed streams; 4 or an out-of-vocabulary ID is not a
consumable step. There are no sampling RNG or hidden tokenizer transitions.
Native context is eight positions (0–7). A ninth consumed ID is rejected
without changing state; there is no wrap, truncation, sliding window, scaling
or extended alias. Text admission counts rendered prompt plus requested
generation allowance; the canonical allowance is two. A final selected token
need not be re-fed to obtain a logit row when no further output is requested.

## Row semantics

One block, hidden width 4, one Q head and one K/V head, both key and value
widths 2. Dense operations are row dot products over the input axis in
increasing index order; no biases or norm. Mathematical `relu(x) = max(x,0)`.

For each consumed token `id` at position `t`, in order:

1. `x = token_embd[id]`; form `q = Wq*x`, `k = Wk*x`, `v = Wv*x`. Native
   positions are identity; no RoPE, learned position, or position bias.
   Append `(k,v)` to layer-0 state; the current position is included.
2. For positions `j=0..t`, logits are `dot(q,k[j]) / sqrt(2)`; exclude all
   future positions, including in multi-row prefill. Use softmax over that
   entire causal interval: max subtract, exp, sum in increasing position,
   divide. Compute attention output `a=sum_j softmax[j]*v[j]` in increasing
   position order, and residual `h=x+Wo*a`.
3. Router linear scores are `Wr*h` in expert-ID order. Select K=2 of 3 by
   descending score, then increasing expert ID on exact score equality;
   do not substitute a tolerance for equality. Over the selected scores only,
   max subtract, exp, sum in selected order, divide, then multiply every
   selected coefficient by exactly `3/4`. No grouping, preselection sigmoid,
   shared expert, renormalization of the scaled coefficients or phase K override.
4. For each selected expert in selection order, compute
   `f_e = Wdown[e]*relu(Wup[e]*h)`; no gated branch. Accumulate each
   `coefficient[e]*f_e` vector from zero in that same selection order;
   call this sum `m`. Form `z=h+m`, then `logits=Wout*z`. No postnorm.

Only the float32 input/output tensor representation and profile below are
pinned, not bitwise arithmetic kernels. Use finite F32 weights, activation,
KV and logits; test scalar F32 (F32 accumulation) against an independent
higher precision interpretation of the exact F32 operands. Roundoff and FMA
choice are covered by the tolerances, not by relaxing route/greedy identity.
No PLE backing/cache, recurrent state, MTP/drafter, shared experts, adapters,
media, or per-phase routing; use target-only. None needs dummy state/tensors.

## Checkpoint and numerical inputs (not expected outputs)

- A and B each: cold uninterrupted chat `aba` with greedy allowance 2. Also
  forced steps `[0,1,2,1,3,2,1]`, covering all rows of prompt and two explicit
  decode operands (forced tokens need not match greedy picks). No padding.
- Chunk/resume: prefill `[0,1]` (both positions 0,1 consumed), checkpoint at
  `next_position=2`, then prefill `[2,1,3]`, then forced decode `[2]`, `[1]`.
  Check same-revision restore from a fresh session versus the corresponding
  uninterrupted rows. For greedy-resume, consume the prompt suffix then
  select up to two as in cold chat; report selected IDs, emitted bytes and
  consumed rows separately. No requirement for a logits row on restore alone.
- A and B each: `bba` changes the early text token but keeps the same final
  position and tail. Compare logits at position 4 (assistant), not router IDs,
  to witness meaningful attention history. Causality control: position 0
  rows for `aba` and `bba` agree, as do A's (respectively B's) position 0 and
  1 rows from full prefill versus standalone prefix `[0,1]`.
- Checkpoint semantic state: layer-0 ordered K and V rows, each `[n,2]`
  logically, row-major by position, F32; `n=next_position`. The caller also
  needs exact prefix token IDs and model/revision/plan, tokenizer/template,
  native position and numerical profile, state layout and adapter identity
  (`none`) for compatibility. These are logical conditions, not a serialized
  checkpoint or API. No additional model mutable state at the split. Reject
  cross-revision explicit restore (or cache miss before execution on implicit
  reuse); reject a requested same-revision prefix/position/layout that does
  not match. No suffix/token consumption or state publication on rejection.
- A then B with identical text/IDs and colliding logical expert IDs (including
  expert 0): B must use its own prefix/KV and experts. To localize a stale
  failure, compare clean B to distinct counterfactuals: inject only A's BOS+a
  KV at the split and use B for all suffix operations and weights; substitute
  only A's expert-0 down tensor slice into B, keeping B's KV and other weights.
  The counterfactuals are oracle diagnostics, not permitted runtime restore or
  cache behavior. The two immutable revisions are the sole positive files.

**Comparison contract.** Exact token IDs, classes, bytes, positions, ordered
selected expert IDs and greedy IDs. For every compared float (router scores,
selected coefficients, attention/QKV/state, expert mix and full logits),
require finite values and `abs(actual-ref) <= 1e-5 + 1e-5*abs(ref)`. Keep
stable non-tie greedy margin at least `1e-3` over the next eligible ID on
canonical rollout. Require at least two different ordered routes, at least
one exact router tie across the top-K cutoff with distinct tied expert
contributions, and at least one nonuniform selected weight pair. For the
cutoff-tie control (choosing the other tied expert instead), and each of
history, clean A/B and the two independent stale substitutions, require a
maximum absolute full-logit delta of at least `1e-3`: history at assistant
position 4, cutoff tie at a consumed `a`, and revision/stale comparisons
at assistant position 4 or the forced-decode rows. These are witness floors,
not reference values; failure blocks the corresponding acceptance claim.

## Structural negative stimuli (derived, not positive inputs)

Perform one change per case. Unless testing integrity itself, derive a
trusted length+SHA from the changed file to reach the intended layer. These
recipes require no model outside the two positive inputs.

| Stimulus from A | Expected boundary and diagnostic subject |
| --- | --- |
| Change only `general.architecture` to `daflash_mod04_bad` (same length), re-pin | Loader parse succeeds; family dispatch refuses unknown architecture with its value/revision. No QFN fallback. |
| Change `daflash_mod04_moe.schema_version` to 2 | Family rejects unknown schema version. |
| Change `daflash_mod04_moe.attention.operator` to `unsupported_attention_ops` (same length as original), re-pin | Unsupported required operator identified and route withheld; no substitute. |
| In `blk.0.attn_q.weight` use shape `[2,4]` instead of `[4,2]`, keep payload bytes and length | Valid loader layout; family rejects wrong shape and names the tensor. |
| Omit `blk.0.ffn_up_exps.weight` and repack | Valid loader layout; family rejects missing required tensor. |
| Encode `output.weight` as type GGML F16 (`1`), same shape, exact binary16 scalars, repack and re-pin | Valid loader layout; family refuses unsupported dtype and identifies tensor. This is not an unsupported GGML wire-code test. |
| Flip bit `0x01` in the first byte of the `output.weight` payload; use original A length/SHA | LOD-02 digest mismatch before index/model publication. |
| Truncate exactly the final byte; re-pin length/SHA | LOD-02 bounds failure for `output.weight` (A's final tensor ends exactly at EOF). |
| Supply A checkpoint for B (same token IDs/geometry), wrong early tokens for same-revision checkpoint, wrong KV length/position, or non-`none` adapter | Pre-consumption compatibility/admission rejection (cache miss is valid for implicit lookup), not post-hoc output mismatch. |
| Request PLE, MTP, recurrent mode or an adapter; or render user `a b`, `<asst>`, or a second message | Specific unsupported capability/text error prior to admission; no allocation of absent features. |
| Render seven `a` bytes with one requested generation token, or force a ninth consumed token | Context budget/step refusal before state changes. |

Diagnostics name the offending field/tensor/operation (and the revision at
the resolver boundary); this spec does not pin prose or an error enum. No
runtime negative has run merely because its GGUF recipe is documented.
