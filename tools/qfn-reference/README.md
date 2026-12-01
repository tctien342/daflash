# CPU reference logits for the pinned QFN pack

Independent, CPU-only reference executor and comparator for the G1 gate of
[`docs/benchmark.md`](../../docs/benchmark.md) ("CPU correctness: golden tokens or logits under
published tolerances"). It runs the **pinned upstream** `qwen4exp` implementation, not Basalt and
not a stored golden set, so a logit match is evidence about the actual UD-IQ4_XS shards.

**Contracts:** `KER-04` (CPU dispatch/fallback), `DEV-02` (CPU executes the advertised QFN graph),
`MOD-02` (graph contents and state), `BEN-01`/`BEN-02` (one question per decision, explicit trial
identity). The comparator prints the artifact digests it scored; the caller records them.

**Non-claims.** A pass covers the recorded token positions and conditions only. It is not bitwise
equality, not throughput, not long-context capacity, not MTP, not a GPU result, and not evidence
for any other pack, quantization, KV type or thread count.

## Pinned identity

| Item | Value |
|---|---|
| Upstream | `ggml-org/llama.cpp` @ `918fe468dbaae80bcdaf975c1b368023f2578ead` |
| Arch | `src/models/qwen4exp.cpp` (1513 lines), sha256 `5f51da12…e6745ab` |
| Model pack | Unsloth Qwen3.8-Flash-Next UD-IQ4_XS, revision `f5d175de…`; shard digests in [`docs/model-assets.md`](../../docs/model-assets.md) |
| Why not Basalt | the Basalt container replaced the PLE table with Q8_0; this pack carries the native IQ4_NL PLE. See `docs/model-assets.md`. |

## Files

| File | Purpose |
|---|---|
| `qfn_logits.cpp` | CPU-only executor: explicit token IDs, one decode call per token, full f32 logits, greedy ID, JSON receipt |
| `CMakeLists.txt` | standalone project over the unmodified pinned tree; one target, every GPU/BLAS backend off |
| `compare_logits.py` | predeclared comparator + strict-JSON receipt; `--protocol v1` (default) or `v2` |
| `build-x86-linux.sh` | reproducible static x86_64 Linux cross build with a private Zig toolchain |
| `build-x86-docker.sh`, `Dockerfile.x86` | Docker `--platform linux/amd64` route (daemon required) |
| `tests/test_compare_logits.py` | comparator tests: v1 and v2 gates, malformed rows, zero-norm, non-finite, strict JSON, v1 replay |
| `tests/make_tiny_gguf.py`, `tests/smoke_runner.sh` | synthetic runner mechanics smoke (no third-party packages) |

## Build

Native (the machine that will run the reference):

```sh
cmake -S tools/qfn-reference -B <private-build> \
  -DLLAMA_DIR=<pinned llama.cpp tree> -DCMAKE_BUILD_TYPE=Release
cmake --build <private-build> --target qfn-logits -j
```

Keep the build directory private. `GGML_NATIVE=ON` is the default for native builds; pass
`-DGGML_NATIVE=OFF` and explicit ISA flags for a portable binary. The build forces every
GPU/BLAS/curl component off and links only `libllama`+ggml statically, so the executable cannot
dispatch GPU work even on a GPU host.

x86_64 Linux cross build (no daemon needed; tested on an arm64 Mac):

```sh
ZIG=<zig binary> LLAMA_DIR=<pinned tree> BUILD_DIR=<private-dir> \
  tools/qfn-reference/build-x86-linux.sh
```

It writes a **static musl** `x86_64` ELF with baseline `AVX2/FMA/F16C/BMI2` (Broadwell and later),
because that is the pinned host class (`KER-04`: AVX2 on Broadwell). The Mac cannot execute it; run
`--selftest` on the evidence host before the reference.

Docker route: `tools/qfn-reference/build-x86-docker.sh` with a running daemon. Not executed for the
current handoff (daemon unavailable); the Zig path was used instead.

## Run

```sh
# CPU-only proof, no model
qfn-logits --selftest                    # device_count=1, type=CPU, gpu_offload_supported=false

# loader acceptance of the real pack, headers only
qfn-logits --model <pack>/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --load-only

# reference logits: one decode call per token, f32 KV, flash attention disabled
qfn-logits --model <pack>/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
  --tokens 9707,279,10188,13,758,9707,264,248044,1234,248046,345,9707 \
  --ctx 16 --threads <physical cores, recorded> \
  --logits ref.f32le --receipt ref.json
```

Repeat the same command and require **byte-identical** `ref.f32le` before scoring. `--logits`
writes every position; the file is exactly `positions × n_vocab × 4` bytes
(12 × 248320 × 4 = **11,919,360** for the protocol fixture). `--load-only` is the first stop/go
check for the pack's header-only shard 1.

Token choice: `9707` first so a one-token probe is a prefix; 12 positions fill the PLE dilated conv
history (kernel 4 × dilation 3 needs 9 prior positions) and complete the first QSA block at position
3; `248044` is the PLE pad/EOS that resets the hash window, `248046` the tokenizer EOS that does
not. Both sides consume explicit IDs, so neither tokenizer nor BOS insertion is involved.

## Output contract

| Producer | Flag | Rows |
|---|---|---|
| this runner | `--logits FILE` | **every** position, token order |
| candidate (`daflash eval`) | `--all-logits FILE` | every position — required for the per-position gates |
| candidate (`daflash eval`) | `--logits FILE` | final position only; not comparable position by position |

The comparator requires the expected number of rows (default 12). A one-row candidate file is an
invalid comparison, not a tolerance failure.

## Compare

```sh
python3 tools/qfn-reference/compare_logits.py ref.f32le cand.f32le \
  --n-vocab 248320 --json g1-receipt.json
```

### Protocol v1 (default, unchanged)

Predeclared gates, per position over the whole vocabulary: greedy equality at every non-fragile
position (reference top-1 minus top-2 margin ≥ `0.01`), cosine ≥ `0.9999`, relative L2 ≤ `1e-3`,
`|cand[g_ref] − ref[g_ref]|` ≤ `0.02`. Fragile positions are reported, not silently passed. The
receipt records both digests, thresholds, per-row metrics and the verdict. Exit codes: `0` pass,
`1` gate failure, `2` usage/unreadable input, `3` invalid comparison (layout, row count,
non-finite value, zero-norm row). Zero-norm and non-finite rows produce a verdict and a strict-JSON
receipt (`allow_nan=False`); they never become `NaN` metrics.

v1 is frozen: its stdout and receipt bytes are unchanged from the revision that scored the November
runs (`sha256 86ff2fe5…`), so a recorded v1 receipt still replays. The committed
[`g1-compare.json`](../../docs/evidence/g1-20261129/README.md) pins its schema in the tests.

### Protocol v2

```sh
python3 tools/qfn-reference/compare_logits.py ref.f32le cand.f32le \
  --n-vocab 248320 --protocol v2 --json g1-v2-receipt.json
```

[`docs/cpu-reference.md`](../../docs/cpu-reference.md) "G1 protocol v2", decided before any v2
result existed. Per position over the full vocabulary, a candidate must meet all of:

| Gate | Bound |
|---|---|
| `KL(reference ‖ candidate)` | ≤ `1e-2` nats per position, and mean ≤ `1e-3` nats |
| `log p_cand(g_ref) − log p_ref(g_ref)` | ≤ `0.05` nats, absolute |
| greedy equality | only where the reference top-1 margin ≥ `0.1` |

KL uses the log-probability form, `Σ p_ref·(log p_ref − log p_cand)`, with the row maximum
subtracted before the normalizer: a large common offset cannot swallow it, and a logit far below
the maximum underflows to `0` (contributing `0` to the sum) instead of producing `inf` or a
division by zero. The receipt keeps v1's raw cosine, relative L2 and `|Δ logit|` per row, plus a
`greedy_mismatches` list, as **diagnostics**: they do not gate. A constant shift of every logit
leaves the distribution, both greedy IDs and the margin unchanged, but moves cosine, relative L2 and
`|Δ logit|`; the raw bounds therefore reject a candidate that differs only by such a shift. Pass
still requires zero invalid rows and every row passing.

The v2 bounds are the predeclared constants above and take **no override**: a caller cannot loosen a
qualification threshold from the command line, and no non-finite value can reach the receipt. Under
`--protocol v2` the v1 gate flags (`--cos-min`, `--rel-l2-max`, `--top1-abs-max`) and
`--margin-floor` are usage errors rather than silent no-ops. Exit codes are shared with v1, and the
input gates are identical: wrong row count, a partial row, a non-finite value and a zero-norm row
are invalid comparisons under both protocols. Zero-norm stays invalid in v2 even though the softmax
of a zero row is defined, so a dump of uninitialised zeros is reported as a broken artifact instead
of being scored as a distribution.

v2 scores artifacts only. It does not run tier 1 of the protocol (per-layer teacher-forced relative
L2 ≤ `1e-4`), which needs the reference's residual and state per layer, and it does not make a
failed v1 receipt into a pass: v1 stays the record of the November runs.

## Tests

The [reduced all-F32 QFN graph differential](tests/qfn-f32/README.md) compares complete Rust and upstream logits on a synthetic 48-layer graph, including seven single-family perturbations. It does not use a model download or qualify the original quantized pack.

The [Q8_0 GDN output differential](tests/qfn-quant-gdn/README.md) compares the packed trunk projection with an exactly dequantized F32 twin. Its private test hook changes one matvec only; neither the standard Rust graph nor the preserved upstream runner is patched in place.

The [Q8_0 output-head differential](tests/qfn-quant-head/README.md) holds all trunk tensors fixed and compares raw versus prepared Rust head dots to native macOS GGML. Its Q8_0 head differs from the original pack's Q6_K head.

The separate [quantized matvec fixture](tests/quant-dot/README.md) runs synthetic rows through pinned CPU `ggml_mul_mat` on the local host. It needs no model. Its [arm64 result](../../docs/evidence/quant-dot-arm64/README.md) is an operator differential, not a logits gate.

```sh
python3 -B -m unittest discover -s tools/qfn-reference/tests -p 'test_*.py'
tools/qfn-reference/tests/smoke_runner.sh <qfn-logits> <private-workdir>
```

The smoke test builds a 14,656-byte synthetic qwen2 GGUF with deterministic noise, checks the
CPU-only selftest, runs two explicit IDs, and re-derives the greedy IDs from the f32le file with an
independent Python argmax. It proves the batch API, single-token loop, file layout and tie-break —
not model behaviour.

## Evidence recorded for the handoff

| Check | Result |
|---|---|
| Native arm64 macOS build (`Apple clang 21`, `cmake 4.4.5`) | binary `b15ea93e…c6069033`; `--selftest` CPU-only; links only `libSystem`/`libc++` |
| x86_64 cross build (`Zig 0.14.1`, static musl) | binary `922ccb5c…25bdb916`; `ELF 64-bit LSB executable, x86-64, statically linked`; no `PT_INTERP`/`PT_DYNAMIC`; AVX2/FMA instructions present; no GPU backend symbols |
| Synthetic smoke | receipt, f32le layout and greedy IDs agree with an independent argmax |
| Comparator tests | 33 tests: v1 and v2 gates, hand-computed directional KL, large offsets and underflow, malformed rows, zero-norm, non-finite, strict JSON, frozen v1 stdout and schema |
| Real-pack load and logits | Two byte-identical x86 reference captures; candidate **failed 0/12 passing rows** ([receipt](../../docs/evidence/g1-20261129/README.md)) |

## Limits and failure modes

* **Header-only shard 1.** The pack's first shard has 0 tensors and no data-section padding.
  `--load-only` is the cheap acceptance check; if the loader rejects it, stop and report rather than
  altering the pack. A private upstream patch would be a new reference identity.
* **Host scope.** `--selftest`, `--load-only` and two identical reference captures passed on the evidence guest with the recorded binary. Do not transfer this result to a different build or ISA.
* **QSA top-k selection is not exercised** at ≤ 2048 cells: every complete block fits the budget,
  so the dense branch runs. The short G1 sequence says nothing about the selection branch.
* **Fused HC / top-k mask.** The CPU backend resolves these fused ops; the HC pre arithmetic was
  verified equivalent to the unfused form, the top-k mask was not compared operation by operation.
  A divergence appears as a logit difference and needs investigation, not a threshold change.
* **Memory.** The runner requests mmap with `check_tensors=false`; this trial did not measure I/O volume, page residency or peak RAM.
* **Determinism.** Fixed thread count and host; the repeat control above is mandatory.
