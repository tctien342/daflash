# Qwen4 support

**MOD-05 · Open. Primary target since 2026-12-04; QFN work is paused.** DaFlash serves Qwen4 checkpoints as variants of the `qwen4exp` architecture, the same GGUF architecture as Qwen3.8-Flash-Next (QFN). Upstream support landed in Hugging Face Transformers ([#51678](https://github.com/huggingface/transformers/pull/51678), `Qwen4MoeFor*` and `Qwen4For*`) and llama.cpp ([#33626](https://github.com/ggml-org/llama.cpp/pull/33626), `model: qwen4`). Both map the Qwen4 classes onto the existing `qwen4exp` graph. Qwen4 differs in geometry, in an optional dense feed-forward network (FFN), and in its tokenizer and chat template. This document specifies those differences. Everything else follows the QFN contracts and the [family extension contract](model-families.md) (MOD-04).

## Variants

The validator selects a variant from checked metadata: `general.architecture = qwen4exp`, `block_count`, `expert_count` and the tensor inventory. It does not use the file name. Each variant has its own pinned geometry table; values are not inferred from defaults. Any other combination fails before publication and names the offending key.

| Key | QFN (pinned) | Qwen4-35B-A3B | Qwen4 dense (e.g. 27B) |
|---|---:|---:|---:|
| Layers (GDN + QSA) | 48 (36 + 12) | 40 (30 + 10) | from metadata |
| QSA placement | every 4th layer | every 4th layer (3, 7, …, 39) | `layer_types` |
| Hidden width | 2,560 | 2,048 | from metadata |
| QSA heads / KV heads / head width | 24 / 2 / 256 | 16 / 2 / 256 | 16 / 2 / 256 |
| QSA indexer heads / width / budget / compress ratio | 4 / 128 / 2,048 / 4 | 4 / 128 / 2,048 / 4 | 16 / 256 / 2,048 / 4 |
| RoPE | partial 0.25 (64 dims), M-RoPE sections 11/11/10, θ = 1e7 | same | same |
| GDN key heads / value heads / head width | 16 / 48 / 128 | 16 / 32 / 128 | from metadata |
| GDN inner width / conv width / kernel | 6,144 / 10,240 / 4 | 4,096 / 8,192 / 4 | from metadata |
| Hyper-connection count / low rank | 4 / 320 | 4 / 256 | 4 / from metadata |
| Routed experts / top-K / width | 512 / 10 / 640 | 256 / 8 / 512 | none (dense SwiGLU) |
| Shared expert width | 640 | 512 | none |
| PLE layer (0-based) / n-gram size / heads / head width | 1 / 3 / 8 / 160 | 1 / 3 / 8 / 128 | absent |
| PLE n-gram vocabulary base | 20,000,000 | 10,000,000 | absent |
| Output gate | sigmoid | sigmoid | from metadata |
| Native context | 262,144 | 1,048,576 | from metadata |
| MTP | 1 layer | 1 layer, built into the quant; also a separate Q8_0 pack | from metadata |
| Vocabulary | 248,320 | 248,320 | 248,320 |

The PLE head offsets, vocabulary sizes and hash multipliers are read from `qwen4exp.ple.*`. They are checked against the variant's pinned values; they are not computed from the HF defaults. A missing or partial PLE key set is valid only for a variant declared without PLE. When a variant has no PLE it allocates no PLE backing, cache or prefetch (MOD-04).

**Dense FFN.** In a layer with `expert_count = 0`, the tensors are `ffn_gate`, `ffn_up` and `ffn_down` (shape `[hidden, n_ff(layer)]`), with no router or shared expert. The FFN is SiLU-gated parallel: `down(silu(gate(x)) * up(x))`. The graph declares a `DenseFfn` operation instead of `RoutedMoe`, and expert residency, transfer and drafter expert bias do not apply. llama.cpp also treats `n_ff_exp` as `n_ff / max(n_expert_used, 1)`. DaFlash requires every width to be explicit and rejects a zero top-K on an MoE variant.

**Implementation boundary.** The pinned `QfnConfig` (fixed `LAYER_COUNT = 48`, one geometry) becomes one entry in a small variant table with the same checked fields. Layer arrays are sized per variant at runtime, and no per-layer index or width constant may remain outside `src/model`. Kernels, backends and the planner read widths from the plan, so a kernel compiled for a QFN width must either be parameterised or declare the widths it supports. A missing width withholds that route with a diagnostic, as MOD-04 requires.

## Tokenizer

- The pre-tokenizer is the same Qwen35 split as QFN. The GGUF tokenizer type is `tokenizer.ggml.pre = "qwen4"`.
- Encoding is tiktoken-style `ignore_merges`: a pre-token found whole in the vocabulary is emitted as that ID without applying merges. Otherwise byte-level BPE proceeds as in QFN. This rule is the only encoder difference. It must be selected by the `pre` value, never by the model name.
- Special-token IDs keep the QFN values: BOS/pad 248,044; `<|im_start|>` 248,045; `<|im_end|>` 248,046; vision 248,053/248,054/248,056/248,057; tool call 248,058/248,059; think 248,068/248,069. Qwen4 adds audio 248,070/248,071/248,076. The generation stop set is {248,046, 248,044}. The validator checks every control ID used by the renderer against the pack's token table.
- Upstream ships a reference encoder (`encoding_qwen4.py`) that tokenizes message data with `allow_special=false`. Its Jinja template is compatibility-only, and re-tokenizing the rendered text may give different IDs. DaFlash already renders by IDs, with structure as control IDs and caller text as ordinary BPE. The reference encoder's IDs are the golden; the Jinja text is not.

## Chat template and reasoning

The renderer selects the template by the identity of the embedded template. These are the Qwen4 differences from QFN:

| Aspect | QFN | Qwen4 |
|---|---|---|
| System preamble | Always emitted with a longer xhigh instruction | Always `<|im_start|>system\nReasoning effort is set to <effort>.`, followed by the tools block when tools are present |
| Effort levels / default | xhigh default | `xhigh`, `high`, `low`, `off`; default `high` |
| Thinking layout | `<think>\n … \n</think>\n\n` | Compact `<think>…</think>` with no separators. Generation prompt `<think>`, or `<think></think>` when the effort is `off` |
| `enable_thinking=false` | — | Same as `off`. Conflicting `enable_thinking` and `reasoning_effort` is a request error |
| History reasoning | — | `preserve_thinking` defaults to true. When false, reasoning is kept only on or after the last user turn |
| Tool results | `<|im_start|>user\n<tool_response>…` | `<|im_start|>tool\n<content>\n<|im_end|>`. A run of text-only results is ordered by the matching `tool_call_id` of the preceding assistant call; otherwise input order is kept |
| Tool calls | XML `<tool_call><function=…><parameter=…>` | Same format; arguments must be an object |
| `developer` role | — | Rendered as `system` |
| Media parts | image, video | image, video, audio. This checkpoint has no audio encoder; audio is out of scope and gets a capability error |

- The output parser treats `</think>` with no newline as the end of thinking, and `<tool_call>` also ends thinking (llama.cpp `compact_think`).
- PRO-04 thinking profiles and AUX-03 `set_reasoning_effort` use the variant's own level set. QFN keeps xhigh as its default.
- The API's `reasoning_effort` accepts `none` and `off` as the same value.
- Sampling defaults come from the pack's `generation_config` when present. Upstream recommends: thinking `temperature 1.0, top_p 0.95, top_k 20`; non-thinking `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`.

## Targets (project owner, 2026-12-04)

DaFlash pauses Qwen3.8-Flash-Next work and makes Qwen4-35B-A3B its primary model. The targets are:

1. the **UD-Q4_K_XL** pack;
2. **streaming QSA K/V** with at most 1,048,576 tokens per slot. The pool starts at 1,048,576 tokens in total and is raised toward 4,194,304 only after it is measured stable;
3. **MTP** speculative decoding, choosing the draft quant from Q2 to Q4 by acceptance;
4. **vision input** (audio is out of scope for now);
5. **LoRA** adapters, built before any real adapter exists;
6. the **private mini-tools**.

The sections below specify each target. QFN code stays in the tree and its tests stay green, but no QFN milestone runs.

## Assets

The pack is Unsloth `Qwen4-35B-A3B-GGUF` revision `742bc191ff171a5678cc369d5d82436612426e23`. The MTP sweep inputs come from ggml-org `Qwen4-35B-A3B-GGUF` revision `139730111990ae9f6dee8c4660d15a3b7a127c95`. Files live under the NVMe model root: `daflash-unsloth-qwen4/<revision>/` and `ggml-org-qwen4/<revision>/`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (backbone, experts, built-in MTP) | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (PLE/engram, IQ4_NL) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-F16.gguf` (vision tower and merger) | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |
| ggml-org `mtp-Qwen4-35B-A3B-BF16.gguf` (MTP sweep source) | 3,763,560,448 | `e013d03a0ec749096d3aeed08579f925072908c0090c459681d6f3b9b4f53910` |
| ggml-org `mtp-Qwen4-35B-A3B-Q8_0.gguf` (MTP reference) | 2,018,664,448 | `2e991bee633773a690a43043c212d24e92baff78075b1c76254e04e7b45c4f9c` |
| ggml-org `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` | 1,288,913,120 | `f77f351497d0f9143b8164a20170468715b77265370f75b5bc06e08c78e54330` |

The first split's metadata has `block_count = 41`, `nextn_predict_layers = 1` and 911 tensors. Layers 0–39 form the target and layer 40 is the built-in MTP layer, which has full QSA attention and a 256-expert MoE.

**Tensor types and the kernel set they require:**

| Tensors | Type |
|---|---|
| Routed gate/up | Q4_K (24 layers) or Q5_K (16 layers) |
| Routed down | Q6_K (24 layers) or Q5_K (16 layers) |
| Shared expert, attention q/k/v/o, GDN `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`, all HC projections | Q8_0 |
| QSA indexer q/k projections, PLE key/value | BF16 |
| PLE convolution | F16 |
| Output head | Q6_K |
| Token embedding | IQ4_NL (row lookup) |
| Router weights and GDN scalars | F32 |
| Built-in MTP layer | Q5_K throughout, BF16 indexer |

The device kernels must cover these types. Porting llama.cpp MMVQ/MMQ kernels with attribution is allowed if they pass the gate.

**Engram swap.** Upstream publishes the PLE table in the second split, with alternative tables (`engram/*-IQ4_NL|Q5_1|Q8_0|BF16`) that replace it. DaFlash pins the split digest it actually loads. A swapped table is a different pack identity, with its own cache namespace and its own qualification; it is not a runtime option.

## Placement

The two RTX 5060 Ti cards report 16,311 MiB each and a PCIe link capped at Gen3 x8 on this host. The first split is 23.0 GiB, about 11.5 GiB of weights per card. That leaves roughly 3.5 GiB per card for the QSA indexer keys, the K/V working rings, GDN state, MTP, workspaces and the CUDA context. The planner places the layers across the two cards and keeps every routed expert resident when the measured budget allows it. If it does not, the coldest experts go to the CAC-08 warm tier and the plan reports how many. PLE is not in RAM (see below). Decode and prefill throughput are measured with `gpu-batch`, not extrapolated from QFN.

## PLE from the SSD (LOD-02, LOD-04)

The PLE/engram table (split 2, 11.5 GB, IQ4_NL) stays on the NVMe array and is **read from the SSD for every lookup; it is not held in RAM** (project owner, 2026-12-04).

**Reading.**
- The route opens split 2 only through the disk-backed PLE reader, using `O_DIRECT` positional reads (io_uring when available). It is never mapped by `--mmap-weights`, never prefaulted, never warmed and never pinned.
- Engine-owned memory for PLE is bounded:
  - the aligned staging buffers and the reads in flight;
  - an optional hot-row cache, off by default.
- The run reports file-backed residency of split 2 as part of acceptance. It must stay near zero.

**Cost.**
- Each token needs 16 rows: 2 n-gram orders × 8 heads, each row 128 IQ4_NL values = 72 bytes. Each row is one aligned 4 KiB read.
- Decode issues a token's 16 reads together as soon as the token is known, and they overlap layer 0, because PLE is applied at layer 1.
- Prefill submits a chunk's reads in one batch and coalesces rows that share a 4 KiB block.

**Measured.** On this host, with O_DIRECT, the split-2 file returned random 4 KiB reads at:
- p50 80 µs and p99 0.86 ms from one thread;
- 41K IOPS from 8 Python threads on 2 cores.

Native io_uring is expected to be higher. The decode and prefill row-wait p95 is recorded beside tok/s.

**Fallback.** When direct I/O is unavailable or misaligned, fall back to verified buffered reads, followed by `POSIX_FADV_DONTNEED` on the read range so the table does not accumulate in the page cache. A fallback is reported, never silent.

## Streaming QSA K/V (CAC-07, required for this route)

**Pool and limits.**
- The pool is a configured size: **1,048,576** tokens summed over live slots initially, raised to 4,194,304 after measurement. A slot may hold up to **1,048,576** tokens (the native context).
- Admission reserves pool tokens per slot. When the pool is full, admission queues or rejects under the scheduler contracts.
- GDN state is a fixed size per slot (30 layers × 32 heads × 128 × 128 f32, about 60 MiB plus conv state) and stays on the device.

**Numerical profile.**
- The route stores K and V in **BF16**: 20 KiB per token (10 QSA layers × K,V × 2 heads × 256). That is 20 GiB for the initial 1M pool and 80 GiB at 4M; f32 would need 160 GiB at 4M and does not fit.
- This is the route's declared profile, not a hidden optimisation. It is qualified by the G1 gate below against the reference, which also keeps its K/V in 16-bit.

**Tiers.** Lossless with respect to the stored BF16 values:
- **Device:**
  - the compressed indexer keys for every token: 128 BF16 per 4-token pool per layer, so 640 B per token, about 0.6 GiB at the initial 1M pool and 2.5 GiB at 4M, across both cards;
  - a per-slot working ring of the blocks the indexer selects, up to 2,048 tokens per layer;
  - the causal tail.
- **Host:** RAM pinned on the GPU's NUMA node, up to a configured budget (initially 32 GiB, which holds the whole initial 1M pool).
- **NVMe:** segment files on the model array (CAC-06) hold what exceeds the RAM budget. The initial pool does not need this tier; it is required before the pool grows past the RAM budget.

**Decode step.**
- Each QSA layer's indexer top-K picks the blocks; the step stages only selected blocks that are missing from the ring.
- Staging starts as soon as the indexer result exists, overlapped with the three GDN layers before the next QSA layer.
- Blocks that stay selected across steps are reused.
- The worst case is a fully new selection: 40 MiB per slot per step, about 6 ms on Gen3 x8.

**Prefill.**
- K/V is written through to the host and NVMe tiers chunk by chunk.
- QSA prefill stages the union of the chunk rows' selections and processes them tile by tile (flash-attention plan).

**Acceptance.**
1. Token-for-token equality with an all-in-VRAM run at a context that fits in VRAM.
2. Then measure, at 128K, 512K and 1M context with 1, 4 and 16 slots:
   - PCIe bytes per token, reuse rate and NVMe reads;
   - decode and prefill tok/s;
   - VRAM and host RAM.

## MTP

**Loading.**
- The loader takes MTP from the main pack (`block_count = layers + nextn_predict_layers`) or from a sidecar GGUF, with MOD-03 identity checks: vocabulary, hidden width, shared embedding and head.
- The built-in Q5_K layer is the default draft.

**Sweep.**
- Produce Q2_K, Q3_K_M and Q4_K_M variants (and IQ2/IQ3 forms where llama-quantize supports them) from the BF16 MTP file. Use llama.cpp `llama-quantize` at a pinned commit that includes #33626, with and without the published imatrix.
- Compare them with the built-in Q5_K and the Q8_0 reference on a fixed prompt set: code, prose, agentic tool use and long reasoning.
- Metrics:
  - acceptance length at draft depth k = 1–4, greedy and with the recommended sampling;
  - draft-vs-target top-1 agreement and KL;
  - draft latency per token on the device;
  - VRAM.
- Every draft is verified, so the draft quant never changes the target's output. "Quality" here means draft agreement.
- **Decision rule:** the default is the smallest variant whose mean acceptance length is within 2% of Q8_0. The VRAM it frees goes to the K/V working rings.

**Sweep result (2026-12-04).**
- Over 6,193 anchors and 10 arms, only the built-in Q5_K passes the rule: 99.01% of Q8_0's k=4 acceptance proxy. It costs no extra VRAM, since its 566 MiB are already in the pack. The best sidecar (Q4_K_M) reaches 95.00%, and Q2_K/Q3_K_M fall further. The built-in Q5_K is the draft.
- llama.cpp's own MTP decode on the two cards is slower than plain decode: 80.4 tok/s with Q5_K and 80.8 with Q8_0, against 86.3 without a draft (3 prompts × 96 tokens). Its greedy output also departs from plain decode at the same position for every draft, which points at batched-verification numerics rather than draft quality.
- DaFlash enables MTP only when it is faster than its own plain decode and its verified greedy output matches plain decode token for token. Depth k is tuned on the device, starting at k = 1–2, where acceptance per verified token is highest.

**GPU bar.** llama.cpp at `74e7f4465`, built with CUDA, all layers on the two cards with a layer split: pp512 2,444 ± 50 tok/s and tg128 92.5 ± 0.8 tok/s (`llama-bench`, 3 repetitions). DaFlash's Qwen4 GPU path is measured against this.

## Vision

**Vision.**
- `mmproj-F16.gguf` holds a Qwen3-VL ViT with 27 blocks, width 1,152, patch 16, spatial merge 2 and a `qwen3vl_merger` projector to 2,048. Its header marks no DeepStack layer (all 27 `is_deepstack_layers` flags are false) and it has no DeepStack tensors, so the encoder produces only the main embedding.
- It follows AUX-05: on-demand load, an embedding cache keyed by media digest and preprocessing, and M-RoPE positions with sections 11/11/10.
- Images and video are in scope.

**Audio** is out of scope for now (project owner, 2026-12-04). This checkpoint has no audio encoder, so requests with audio parts get a specific capability error.

## LoRA (PRO-02, PRO-03)

**Formats.** PEFT safetensors and llama.cpp GGUF adapters (`general.type = adapter`).

**Targets.**
- QSA `q_proj`, `k_proj`, `v_proj` and `o_proj`;
- GDN `in_proj_qkv`/`in_proj_z` (fused as `attn_qkv_gate`) and `out_proj`;
- shared-expert gate, up and down.
- Routed-expert and HC adapters are rejected with a diagnostic until specified.

**Fixtures without a real adapter.** No real Qwen4 adapter exists yet, so fixtures use deterministic synthetic adapters: seeded A/B over the real base shapes at ranks 8 and 16, with alpha scaling. They are checked three ways:
- per projection, against an f64 reference of `W₀x + s·B(Ax)`;
- the whole model, against llama.cpp `--lora` with the same synthetic adapter in GGUF form, on the frozen prompt;
- per-row batching, with two adapters plus base rows in one step, for equality with separate runs.

Cache and prefix identity include the adapter digests and effective weights.

## Mini-tools (AUX-01 to AUX-04)

**Template.**
- The Qwen4 template renders the tools block after the effort line in the system turn, and `engine_mini_batch` is advertised there.
- Calls use the XML `<tool_call><function=…><parameter=…>` format.
- Results return as `<|im_start|>tool\n…<|im_end|>` messages.

**Thinking boundary.**
- A `<tool_call>` ends Qwen4's compact thinking. After a private result, the engine continues the same assistant turn with a fresh `<|im_start|>assistant\n<think>` generation prompt, and preserved reasoning stays in history.
- This sequence is checked against the reference encoder's token IDs before it is enabled.

**Unchanged.** Calculator, datetime, helpers, journal and the rule that only client tools reach provider SSE are as specified in AUX-02 to AUX-04.

## Qualification

1. **Schema, tokenizer and template:**
   - the variant table accepts QFN and Qwen4-35B-A3B, and the real UD-Q4_K_XL metadata and all 911 tensors validate;
   - token IDs match the upstream reference encoder on the fixed case set in "Tokenizer" and "Chat template";
   - wrong-variant and missing-key cases fail with diagnostics.
2. **Golden:** llama.cpp at a pinned commit that includes #33626, run on CPU with the same UD-Q4_K_XL pack and the frozen 128-token prompt rendered with the Qwen4 template. It supplies full logits and greedy tokens. Thresholds are derived with the same method as QFN G1 v3 and recorded per route.
3. **CPU path:** a G1-style run against the golden, with router IDs and weights compared on probe rows.
4. **Device route:** T4 on the two-card resident placement, then one batched `gpu-batch` bench for decode and prefill.
5. **Targets:**
   - PLE served from the SSD with near-zero file-backed residency, plus its row waits;
   - streaming K/V at 128K and 1M;
   - the MTP sweep table and its decision;
   - vision against the upstream processor;
   - synthetic LoRA, three ways;
   - mini-tools against reference IDs.
6. **Isolation:** QFN and Qwen4 served in sequence share no expert, prefix, checkpoint, adapter or drafter state.

The dense Qwen4 variant enters the variant table only when a released checkpoint exists, and it then repeats steps 1–4.
