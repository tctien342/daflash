# Agent tools

Run these tools from the DaFlash root with Python 3.10+ on macOS or Linux. They use the standard library. Production inference dependencies have yet to be specified. The [simulator](../sim/README.md) builds offline with Cargo.

| Command | Inputs, outputs and side effects |
|---|---|
| `python3 tools/doctor.py` | Reports the OS, Python, Git, SSH, rustc/cargo, rustfmt and Clippy versions. Returns 1 if the local development toolchain is incomplete. |
| `python3 tools/bench.py key examples/bench.json` | Canonicalizes the manifest and prints its SHA-256. Reserve, finish and recover write to the host-local SQLite database selected by `--db`. [Protocol and exit codes](../docs/benchmark.md) |
| `python3 tools/host_lease.py status` | Reads the default advisory lock state on the NVIDIA guest. `run` holds a descriptor for one foreground command. Workload side effects depend on the child command. [Permissions and SSH disconnects](../docs/nvidia.md) |
| `python3 tools/cgroup_headroom.py --help` | Read-only Linux host sample for a verified live LXC lease holder: host `MemAvailable` and minimum headroom under its cgroup v2 ancestors. See the [input identity and exit codes](../docs/nvidia.md#host-memory-headroom). |
| `python3 tools/check_qfn_inspect.py parse FILE` | Validates the three-line inspector stdout against pinned revision, four shard totals, tensor count, PLE row identity/digest and `text_ready=false`. Offline only. |
| `python3 -B tools/cpu_trial_quiescence.py check POLICY.json SNAPSHOT.json` | Offline check of a collector's service, process, listener, queue and per-GPU observations. A pass never grants a lease or proves memory headroom. `replay-services` reports only the historical unit rows, never full admission. See the [prepared trial record](../docs/evidence/g1-prepared-candidate/README.md). |
| `python3 tools/check_cpu_chat.py --port PORT --content 'Hello?' --expect-prompt-tokens 54 --binary PATH --out NEW.json` | On an **already authorized** preloaded loopback server only: close after the opening role frame, then check a second stream, usage, text and EOF. Wire observation does not prove internal cancellation or absence of state carryover. Local socket fixtures only; physical execution is on hold after G1 failed. |
| `python3 -B tools/compare_only.py PLAN.json BUNDLE.json --plan-sha256 PLAN_SHA --bundle-sha256 BUNDLE_SHA` | Reads local receipts and reports conditional differences between matched settings. Exit `0` means a report only; it does not qualify hardware, select a winner or set a default. See the [offline comparison protocol](../docs/prefill-comparison.md). |
| [QFN CPU reference](qfn-reference/README.md) | Builds the independent pinned upstream CPU runner and compares per-position logits using predeclared G1 gates. Run its comparator tests separately with `python3 -B -m unittest discover -s tools/qfn-reference/tests`. |
| `python3 tools/test_affected.py [--base REV] [--run]` | Maps the branch's changed paths (against the `gm/integration` merge-base by default) to the test-ladder rungs they need and prints the T0 commands; `--run` executes only T0 with `CARGO_BUILD_JOBS=4` and stops at the first failure. Reads git and `src/lib.rs`; a plan is not evidence that a rung passed. |
| `python3 -B -m unittest discover -s tools -p 'test_*.py' -v` | Tests ledger and lease contention, the inspect comparator and gate policy, and commit messages. Uses temporary directories and runs without server access. |

For an observed inspection, run `python3 tools/check_qfn_inspect.py parse inspect.stdout`. The parser checks all 12 output fields/conditions; it neither opens the pack nor grants a lease. See the [physical G1 receipts](../docs/evidence/g1-20261129/README.md) for the completed trial. Do not repeat an inspection to regenerate documentation.

For a future authorized inspector with a different identity, `plan --binary-sha256 SHA --build BUILD --machine HOST --runtime OS --out NEW_DIR` writes its ledger manifest and prints its key. The reusable preflight checker requires ≥100 GiB available headroom, cgroup admission, the complete model snapshot, empty GPU/engine process lists and a stopped Basalt (no PID or listener on 8100). Missing observations block. These v2 checks are stricter than the historical v1 receipt; the collector must still verify live jobs/services and lease ownership before any pack read. Match competing processes by executable, not by a directory substring. Manifest slot/output values for inspection are **ceilings**: zero tokens and zero measured slots. One-release orchestration stays with the raw trial, not with this parser.

If a rustup toolchain is missing the linter or formatter, use `rustup component add clippy rustfmt`. The simulator requires Rust 1.85 or later.

## CPU release artifact audit (DEV-01)

```sh
python3 -B tools/release_audit.py --target aarch64-apple-darwin target/aarch64-apple-darwin/release/daflash
python3 -B tools/release_audit.py --target x86_64-unknown-linux-musl target/x86_64-unknown-linux-musl/release/daflash
python3 -B -m unittest discover -s tools -p test_release_audit.py -v
```

The audit uses the Python standard library and can inspect either target from a supported host. It reads one local artifact into memory and prints JSON to stdout. It does not execute or modify the candidate. `artifact.identity` gives the SHA-256 and byte count independently of the verdict. `observed` describes the binary format, architecture and declared direct loads, not the requested target or the build provenance.

For Darwin, the baseline is a thin macOS arm64 Mach-O executable with no required direct load named for CUDA, CUDA Runtime, cuBLAS (including cuBLASLt), or Vulkan. Required re-exports count; weak loads are listed separately. For the Linux musl build target, the baseline is an x86-64 ELF executable with neither `PT_INTERP` nor `DT_NEEDED`. Static PIE may have `PT_DYNAMIC`; its presence alone is not a dependency. Static ELF metadata does not establish which libc or compiler was used. Pin the actual Cargo target, source inputs and toolchain separately.

Exit `0` means the static checks passed. Exit `1` means observed metadata failed a check (for example, the wrong target or a required dependency). Exit `2` means the artifact was unavailable, its metadata was malformed or unsupported, or the command line was invalid. Unavailable artifacts have no identity. Unsupported formats, such as universal Mach-O, retain identity if read successfully but cannot pass. A pass does not test loader compatibility, transitive or runtime loads, startup on a clean CPU-only machine, device discovery, model serving, parity or performance. See the [DEV-01 contract](../modules/backends/README.md) for the remaining runtime requirements.
