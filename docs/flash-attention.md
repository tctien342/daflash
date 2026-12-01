# Automatic FlashAttention dispatch

KER-03 covers forward inference for attention operators declared by the model. The kernel registry owns selection. CUDA and Vulkan own their device code. The scheduler supplies ready rows and places work near its KV pages. **First delivery is the RTX 5060 Ti (SM120).** Qualify other NVIDIA generations and Vulkan independently afterward. The ordinary attention route remains available throughout rollout.

## What auto selects

Auto is the default, with no user setup. Probe the actual device and driver. For each eligible call, choose the fastest qualified implementation for the workload and quality profile, including ordinary attention among the candidates. Version names identify implementations. A newer FlashAttention version has no selection priority. The same device may select different kernels for prefill, verification and decode.

Reuse the existing kernel registry and timing records. Match the physical device, backend, driver and kernel build, operator, head geometry, activation and KV formats, accumulation precision, page layout, mask, phase, and buckets for ready queries and selected KV length. Check tile, alignment, shared memory and scratch limits before submission. Use shipped, validated defaults on first use. An unknown combination takes the ordinary compatible path while its candidate awaits qualification. Avoid a benchmark sweep during startup or on a live request. Record the chosen variant and fallback reason. Reprobe after a driver or device generation change.

| Rollout | Candidates to qualify |
| --- | --- |
| First, RTX 5060 Ti (SM120) | Compare a device-compatible fused online-softmax implementation against ordinary attention on QFN. Include the upstream FA4 SM120 forward path if the pinned build accepts the actual head dimension, KV layout and mask. Measure any packing or conversion it requires. A native tiled kernel consuming selected pages is a candidate when a library cannot express QSA efficiently. |
| Later, RTX 20 (Turing SM75) | Provide a Turing-targeted forward kernel where feasible. Test FP16 input and FP32 accumulation within the profile. Ship compatible device code. A passing smaller-head fixture does not qualify dimension 256. Use ordinary attention for the uncovered cases. |
| Later, RTX 30 (Ampere) and RTX 40 (Ada) | Evaluate FA2-class forward kernels and native tiled kernels on each target. Qualify GQA, head dimension, masks and pages separately. |
| Later, other NVIDIA targets | Evaluate Hopper-specific FA3 or compatible alternatives on Hopper, and compatible FA4 or alternatives on datacenter Blackwell. Record physical evidence for each generation before enabling its winning variant. |
| Later, Vulkan including systems without CUDA | Start with tiled SPIR-V compute using workgroup memory and online softmax. Use subgroup operations only with supported compute stage, operations and subgroup width. Optionally specialize for cooperative matrices after checking enabled features, advertised matrix shapes, types, scope, accumulation and device limits. Qualify each device/driver path. An ordinary compute shader or CPU serves other cases. |

## QFN execution and memory

The pinned model has 12 QSA layers and 36 recurrent GDN layers. GDN keeps its recurrent execution. QSA has 24 query heads, two KV heads, key/value width 256 and indexer top-K 2048. Read these from the model descriptor. The GGUF weight quantization does not determine the KV or attention arithmetic dtype. [Model geometry](../src/model/config.rs) and [QSA reference](../src/cpu/qsa.rs).

1. The QSA selector produces each query's visible complete blocks and incomplete causal tail once. Pass those indices, sequence and page-table offsets, logical positions, per-row lengths and KV layout to attention. Preserve indexer ranking, RoPE convention, grouped heads and output gate. Plain causal attention alone cannot implement this selection.
2. Read the selected blocks in place when supported. Reuse K/V tiles across eligible query heads without expanding the two stored KV heads to 24. Accumulate a stable online softmax and weighted values without storing a full score matrix. Apply validated KV unpack/rotation at its consumer. A gather-based library adapter must budget its scratch and include the gather in its comparison. Keep KV pages, block lists and scratch alive through the completion event.
3. Prioritize cache-miss prefill, then ready MTP verifier rows across slots. Preserve each query's causal frontier within a proposed span. Draft rejection, retry and cancellation must publish KV only through the accepted frontier. Reuse prefix pages and existing slot ownership. A lone request proceeds immediately. For single-token decode, test split-KV only where the selected KV count warrants parallel partial reductions, including their merge cost.
4. Keep pages on their owning device when possible. Account for staging or peer transfers in the decision. The backend registry deduplicates CUDA and Vulkan views of the same physical card. Unsupported capability or failed pipeline creation falls back before mutation. After submission, use the existing event and replay rules to prevent a duplicate KV append.

## Acceptance and promotion

- First run a reference-backed comparison for one real SM120 QFN layer. Include short rows, a partial pool, an exact pool boundary, sequences longer than the selection budget, noncontiguous selected pages, and different selections for different queries in the same batch. Compare selection indices, outputs and KV frontier. Then compare graph logits and emitted or accepted tokens under the declared profile. Lossless admission uses its existing numerical contract. Lowering precision requires the applicable profile.
- Compare ordinary attention and each eligible candidate with the same inputs, prefix reuse, dtype, page layout and placement. Measure selection, gather or conversion, attention, split merge and synchronization separately. Record temporary bytes, KV traffic where observable, fresh prefill tokens/s and time to first token. For decode and verification record total committed output tokens/s and accepted draft tokens. Run the existing matched 1/2/4-slot protocol and include mixed sequence lengths. [Benchmark ledger and reuse rules](benchmark.md).
- Enable a winning bucket automatically after correctness and benefit are demonstrated on its target. Reuse existing evidence with a matching identity. Exercise the same release with an unsupported shape, masked fast-path features, missing GPU backend, cancellation in flight, and zero CUDA devices. Verify route, output and state. Simulation covers dispatch logic. A physical SM75 or Vulkan result is required to advertise that accelerated target and is independent of the SM120 release.
- The first milestone is achieved when normal serving on the RTX 5060 Ti selects the qualified fast path without a flag and the ordinary path still passes its fallback cases. Record implementation and evidence in the [release matrix](acceptance.md).

## Implementation references

- [Upstream FlashAttention implementations](https://github.com/Dao-AILab/flash-attention), [SM120 forward kernel](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd_sm120.py) and [FA4 paper and benchmark hardware](https://arxiv.org/abs/2603.05451).
- [Turing forward implementation](https://github.com/ssiu/flash-attention-turing) and [Flash-Decoding algorithm](https://pytorch.org/blog/flash-decoding/).
- [Vulkan subgroup capability queries](https://docs.vulkan.org/guide/latest/subgroups.html) and [cooperative matrix property enumeration](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR.html).
