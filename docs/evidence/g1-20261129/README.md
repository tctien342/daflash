# G1 CPU result: verified pack, failed numerical parity

The frozen DaFlash scalar CPU candidate ran the original QFN UD-IQ4_XS graph, but **none of the 12 logits rows passed** the [predeclared comparison](../../cpu-reference.md). All four trial records below are complete: their validity checks concern inspection and capture, not agreement between engines. Do not use the candidate to qualify a lossless stream, release readiness or throughput.

| Trial | Evidence and ledger key | Result |
|---|---|---|
| Inspector | [Receipt](inspect.json) · `2db7e5da2bd753eacd0383163aa9e97a1f6c8e794141c555bd80ea12c64990d8` | Attempt 2, 19/19 checks. Attempt 1 aborted: the competing-process detector matched its own wrapper. It is not an additional successful replicate. |
| Candidate | [Receipt](candidate.json) · `25bc421ceb3f4e768146c68aec8d608e40a24344edb1e788a78696eed9e9df74` | Attempt 1, 17/17 capture checks. One sequence, no sampler or Chat renderer. |
| CPU reference, replicate 1 | [Receipt](reference-1.json) · `1dc3b2c06a254e4a0078b155554d087e010141d80b7f250cc1b028729e3e9069` | Attempt 1, 10/10 checks. |
| CPU reference, replicate 2 | [Receipt](reference-2.json) · `357bfe8ff6bda898a1fbfc3dc2f36dbf5db137ed7bfa255d4a143ef4a76ce036` | Attempt 1, 10/10 checks. Fresh process; byte-identical logits. |

**Pack identity.** The inspector authenticated all four [pinned shards](../../model-assets.md) at revision `f5d175de2cf7f720d45d6064019a81fcf056e986`: 93,672,359,738 file bytes, 1,224 tensors. The native IQ4_NL `per_layer_token_embd.weight`, shape `[160, 320001536]`, decoded row zero to 160 f32le values with digest `e434adca0a510d646d239c6462b7cac835b0bcd49820bb9ba90ac0006e7774f4`, matching the independent row probe. The inspector reported `pack_verified=true text_ready=false`.

**Execution.** `daflash eval --all-logits`, binary `19152efe3cffc84f5c612d5b324e60098dd947d03b1058e7b6ba9b7a10992cd9`, used explicit IDs `9707,279,10188,13,758,9707,264,248044,1234,248046,345,9707`. The reference used `qfn-logits` binary `922ccb5cb1d24a64c5aef93df8136633aa91d31f007fca410c6bac3f25bdb916`, pinned llama.cpp `918fe468dbaae80bcdaf975c1b368023f2578ead`, CPU only, 32 threads, context 16, F32 KV, flash attention disabled, one decode call per ID. Each file is 12 × 248,320 f32le = 11,919,360 bytes, with no non-finite values. Neither inference path required a GPU. This was not a driver-absence or performance test. Both owners reported their leases released; Basalt was left stopped.

**Verdict.** The [full comparator receipt](g1-compare.json) uses zero-based positions. Greedy differed at positions 1 (`1558` reference / `2614` candidate), 4 (`382` / `1210`), and 8 (`69` / `248044`). No position had a fragile reference margin. The nine greedy matches did not satisfy the full-vector gate either.

| Metric | Required per row | Observed worst |
|---|---:|---:|
| Cosine | ≥ 0.9999 | 0.957971 |
| Relative L2 | ≤ 0.001 | 0.295650 |
| Absolute error at reference greedy token | ≤ 0.02 | 2.012725 |

No single operator is implicated by these final logits. Preserve the reference captures and this failed comparison. Use synthetic local operator differentials to distinguish hypotheses before requesting any new physical diagnostic.

## Replay without model access

The JSON files here are copies of the receipts, not new executions. The raw dumps and one-off orchestration remain outside Git. With access to the original local artifacts, run the following from the repository root and use a **new** output path (the comparator can overwrite an existing file):

```sh
ref=/tmp/daflash-oracle-t37g/attempt-20261129T091035Z-fe683c
cand=/tmp/daflash-m1-assets-t37g/g1/eval-attempt1/candidate.f32le
cmp "$ref/rep1/ref.f32le" "$ref/rep2/ref.f32le"
shasum -a 256 "$ref/rep1/ref.f32le" "$cand"
out=$(mktemp -d)
python3 -B tools/qfn-reference/compare_logits.py "$ref/rep1/ref.f32le" "$cand" \
  --n-vocab 248320 --expect-positions 12 --json "$out/replay.json"
# Expected exit 1 (valid comparison, failed gate), not 0 or malformed input.
cmp "$out/replay.json" docs/evidence/g1-20261129/g1-compare.json
```

Expected SHA-256: reference `8fd3fb31d9dd5ab701a2ecb81103f3408a0e4c5bb2a861a219ef0f954fc6b8e5`; candidate `207b97dc583aa98250a18f764e2ff70bcef7c99f715f38f4c72bee43ca3fb0fc`. The coordinator reran this offline and reproduced the exact comparator JSON (`07f3fdba3a08626a71294d6af4092473e30b8db930186abb2687dbabc950d426`). If files have moved, compare the digests, rows, protocol and summary: the JSON also records the paths supplied.
