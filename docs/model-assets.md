# QFN model assets and prior evidence

DaFlash consumes the upstream **UD-IQ4_XS** variant of Unsloth Qwen3.8-Flash-Next directly. The target pack consists of four original GGUF shards. Use the PLE representation encoded by those shards. The Q8_0 PLE replacement belongs to the historical Basalt pack. [Pinned upstream directory](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-IQ4_XS)

The NVIDIA asset root is `/srv/qwen38-models/daflash-unsloth/f5d175de2cf7f720d45d6064019a81fcf056e986`. Under `UD-IQ4_XS/`, filenames follow `Qwen3.8-Flash-Next-UD-IQ4_XS-NNNNN-of-00004.gguf`. The manifest records byte sizes and SHA-256 values published with that revision.

| Shard | Bytes | SHA-256 |
|---|---:|---|
| 00001 | 10,946,618 | `93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef` |
| 00002 | 49,604,491,008 | `13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb` |
| 00003 | 15,256,783,680 | `f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87` |
| 00004 | 28,800,138,432 | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |

The four shard files total **93,672,359,738 bytes (87.24 GiB)**, including the native IQ4_NL PLE tensor's **28,800,138,240 packed bytes (26.82 GiB)**. Do not add the table's size to the shard total or count header/padding as PLE payload. The full anonymous snapshot route includes these bytes in its weight budget; that weight budget is not peak RAM. The production target is [authenticated disk-backed PLE](../modules/loader/README.md#disk-backed-ple-acceptance), with bounded optional RAM caching, adaptive demand mmap/positional/direct I/O where supported, and bounded prefetch. Do not claim a memory saving until the running path and its actual residency are verified.

## Evidence to reuse

- On the dual E5-2683 v4 host, the Basalt AVX2 expert parity and native model-file tests passed. The two RTX 5060 Ti cards passed directional peer access checks. Three matched 400-token prose requests gave a median native decode rate of 86.3 tok/s for Basalt IQ4_XS with INT8 KV. Cite the route, model and workload when using this number. Original benchmark (private development receipt)
- Basalt's separate 123,247,377,497-byte IQ4_XS/Q8PLE container was built by replacing its PLE table. Its donor payload matched the published Q8_0 shard after reconstructing that shard's header, and the writer verified 16 copied section digests. Container and donor verification (private development receipt)
- The restored Basalt configuration passed three exact Responses canaries, including two overlapping profiles. Serving receipt (private development receipt)

The original Basalt acceptance stands. Start DaFlash without collecting another QFN trace, generating a new Basalt golden set or rerunning Basalt. Check the Rust implementation with focused fixtures for the contracts it changes. Findings from the custom Basalt pack identify prior behavior and do not establish bitwise equivalence with the upstream GGUF or throughput for DaFlash.
