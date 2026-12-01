# Kernel registry and fusion

The registry takes the operator graph, each packed tensor's dtype and quantization, ISA or device, shapes and strides, alignment, mask, per-row LoRA and K, workspace and dependency events. It chooses a qualified kernel or a scalar/reference path. The backend submits the work and returns an event. Rust holds views, leases and workspaces through the final consumer. Reuse native kernels behind a narrow, versioned C ABI with explicitly sized descriptors and typed errors.

| ID | Contract |
| --- | --- |
| KER-01 | For small decode batches, use a packed matvec that unpacks blocks during accumulation. Fuse scale and bias when the graph permits. For prefill and large ragged batches, use GEMM when its benefit outweighs gathering, padding and synchronization. Cache variants by architecture, driver and build, operator, quantization, layout, shape bucket, numerical contract and fusion. Avoid repacking per slot. |
| KER-02 | For MoE, build one row-to-expert table per layer. Group by expert, device and layout. Compute the gate and up projections together with activation, keep intermediates close to the down projection, then scatter and perform the weighted reduction for the correct token. Preserve top-K, routing weights, LoRA and the approved order and precision. Reuse each weight across rows before eviction. |
| KER-03 | Use tiled online softmax for attention prefill when supported. Decode reads paged KV. Fuse INT8/ROT unpacking with the consumer when layouts permit. Track the causal mask, positions and RoPE, KV table and offsets independently per sequence. Apply recurrent updates in order with explicit snapshot boundaries. Capture graphs only for stable addresses and shape buckets, and invalidate them when the allocation generation changes. |
| KER-04 | Dispatch CPU kernels by detected ISA. Provide portable scalar execution, use AVX2 when supported on Broadwell, and enable other ISAs only with validated kernels. Choose each target operator by its stored dtype, including Q2_0 expert down projections in layers 8 and 10 and mixed Q6_K/Q8_0 dense projections in the original UD-IQ4_XS pack. An optional Q2_0 drafter is a separate path; it must never replace or reinterpret target weights. Router and norm also follow the pack metadata. Unpack into registers, reuse quantized activations and tile for CPU caches. A missing ISA must leave a semantically correct execution path. |
| KER-05 | Compare fused and unfused variants for real shapes, accounting for register spills, occupancy, scratch space, padding and batch wait. Keep fusion within LoRA nonlinear boundaries, write dependencies and per-row quality compatibility. Give profiling its own collection budget. |

## Portable GGUF rows (KER-01, KER-04)

`src/kernels.rs` takes a `manifest::DType` and exactly one packed row in
little-endian GGUF layout. `decode_row(dtype, packed, out)` writes its `f32`
values; `dot_row(dtype, packed, input)` consumes them directly against `f32`
activations without a decoded row allocation. The dot multiplies and adds in
row order in `f32` without quantizing activations. The caller owns the byte slice
and float buffers. Unaligned rows are accepted. An empty width, partial block,
or overflowing byte count is rejected; short and trailing packed bytes are also
rejected. On rejection, the destination is unchanged.

The target pack uses F32, BF16, Q2_0, Q5_0, Q6_K, Q8_0, IQ2_S, IQ3_XXS,
IQ4_NL and IQ4_XS. F16, Q4_K and Q5_K are also covered by fixtures; they are
not required by the pinned pack. The native PLE embedding table uses IQ4_NL
(code 20), with five 18-byte blocks per 160-value row.

To consume the first PLE row after schema validation, use the loader's tensor
lookup and read the first `DType::row_bytes(shape[0])` bytes relative to that
tensor, not relative to the shard. Pass the tensor's own dtype and a
`shape[0]`-element destination. This checks row consumption, not text readiness;
it does not execute the model graph, qualify an ISA variant, or measure throughput.

Verify with `cargo test --offline --locked --lib kernels`. The block layouts and
independent golden outputs use the [GGML C reference at `918fe468`](https://github.com/ggml-org/llama.cpp/tree/918fe468dbaae80bcdaf975c1b368023f2578ead/ggml).
To regenerate the goldens, use the two packed blocks constructed by `check` and
run them through the corresponding `dequantize_row_*` in `ggml-quants.c`,
`GGML_FP16_TO_FP32` for F16, `GGML_BF16_TO_FP32` for BF16, or an identity
copy for F32. Hash the resulting
little-endian `f32` bytes, then compute a separate scalar dot in C with the
activation sequence in `check` and contraction disabled (`-ffp-contract=off`).
The fixture checks all decoded lanes, the final block, an unaligned buffer and
nonuniform dot inputs. These are CPU fixture results, not model-quality evidence.

For numerical comparisons, distinguish `dot_row` (original f32 input) from upstream CPU `mul_mat` (may convert its right-hand operand once before dotting rows). See the [synthetic differential](../../docs/evidence/quant-dot-arm64/README.md). `kernels::prepare_projection_input` offers a separate reusable activation for each projection and `PreparedInput::dot_row` consumes it without allocating per output row. This scalar kernel is not the production CPU graph's matvec and its f32 row-order accumulation is not an x86 SIMD implementation. Weight decoding goldens alone do not qualify the projection path. Do not alter the semantics of the row accessor used for embedding gathers.

**Acceptance.** Compare against a scalar/reference implementation for final blocks, odd strides, mixed quantization, masks, variable K and weighted LoRA. Compare logits, distributions and decode results against thresholds specified in advance. Use matched A/B/A trials for fused and unfused paths with 1, 2 and 4 slots and the same fresh tokens, PLE, layout and topology. Measure launches, DRAM bytes and committed tokens per second. Test cancellation with a graph in flight and verify output lifetimes.
