---
name: daflash-gguf
description: Implement or review the Rust loader for DaFlash's upstream Unsloth GGUF shards, including mixed quant layouts, checked byte ranges and mmap lifetimes.
---

# Work on the GGUF loader

Start with [MOD-01](../../../modules/models/README.md), [LOD-02](../../../modules/loader/README.md) and the [reference assets](../../../docs/model-assets.md). Use the quantization encoded for each tensor in the original shards. The Basalt container has its own layout and historical evidence.

For an offset or layout change, build the smallest in-memory or temporary-file fixture that hits the branch. Verify split indices, shard count, alignment, type-specific block dimensions and byte count. Use checked arithmetic for dimension products and for adding the aligned data-section start, tensor offset and encoded length. Reject truncated, overflowing or unsupported layouts before exposing a tensor view. Cover a valid range ending exactly at EOF and a range extending one byte past it.

Keep a read-only mapping alive for every view and every outstanding asynchronous consumer. Hand off a mapping owner and checked range across task boundaries. Use a bounded read or copy when the consumer requires stronger alignment or lifetime guarantees. Exercise cancellation and unmapping at the last consumer's completion boundary.

Run the owning crate's CPU tests on the Mac. Reuse archived Basalt results for facts already measured. Reserve a new benchmark only for a question about the new implementation that existing evidence cannot answer. Report the affected contract, tensor layout and observed failure or test result.
