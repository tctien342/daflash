# Wave 2 offline integration receipt

The 16 paths in the frozen Wave 2 delta were picked up unstaged on dirty `main` at base `6da79e71b097e9140a8d02927f9201d63a00dd5c` after independent scratch replay and explicit release for that archive. This receipt and the `PROGRESS.md` entry are separate from the frozen delta.

| Identity | SHA-256 |
| --- | --- |
| #32 archive | `524c00f4cccb9c8532fc2ba963f1a8f78170604544441ba531dcab1fcde51f5c` |
| Inner `SHA256SUMS` | `9e1277722bc6940f63051f3cd626b45d9441589796b2a34d5fd6536d22a91bd4` |
| `w2-delta.json` | `9f4de9adf828a4e4c01f8ebdda13a08814937ddc3d3f13671624ce8ec8458175` |
| `w2-integration.patch` | `5fb135d8229e2b53f72dca0fb5279df74eb19ca2e43f33b0352f7515ae8dada0` |
| #33 main post-patch manifest (before this receipt and progress entry) | `7f842f4aef73424f41e3c03b29a1c43e06cda7c7b6c3854239c6c184740fc51a` |

Scratch replay authenticated the outer archive and 92 member hashes. Both scratch and main matched 16/16 exact before and after images. At the main byte gate, all 237 paths outside the delta were unchanged, including all 41 protected paths. The four owner documentation overlays did not overlap the patch; their hashes were checked before and after. `docs/acceptance.md` remained untracked. The newer compare-only tool and documentation, the release-audit README and `AGENTS.md` were not part of the pickup. The index remained unchanged. Main manifests and logs are retained at `/local/private-path`.

## Checks rerun on main

Rust/Cargo 1.96.0 on macOS arm64, with a fresh scratch target directory and no network access.

| Command | Result and scope |
| --- | --- |
| `cargo test --offline --locked --lib cpu::boundary_diff` | 5/5. DEV-02/KER-04: compares captured boundaries on the reduced CPU graph. The injected post-PLE difference identifies the first *captured* divergence, not a proven faulty operator or G1 cause. |
| `cargo test --offline --locked --lib serving::admission::tests` | 8/8. SLT-01/03/04, SCH-01/03/06: private FIFO, expiry, cancellation, charge and slot reuse fixtures; production Chat stays immediate and byte-first (`Q=0`). |
| `cargo test --offline --locked --lib serving::verification::` | 2/2. DEC-02/03/05, SLT-03/04: greedy accept-then-correct against a reduced target-only control and detach before enqueue; no successful terminal or unearned usage after detach. This is not a client ACK or production speculation. |

## Evidence reused from the frozen #32 cut

- The independent lane red/green and combined checks passed: 213 library, 2 CLI and 11 integration tests (4 existing ignores), including the W1 reduced HTTP FIN and four-slot survivors tests; simulator 4/4; Python 141/141 on the W1-based cut and reference comparator 15/15; root and simulator format and Clippy passed. The newer compare-only files on main are not covered by the 141-test count. Neither the red controls nor these full suites were rerun on main.
- The initial musl cross-link failed when Darwin `cc` received GNU linker options. On identical source, the offline linker-only retry with `rust-lld` in GNU mode passed. The audited ELF64 x86-64 static PIE had neither `PT_INTERP` nor `DT_NEEDED`. Release dependencies matched W1 and the test-only diagnostic and private fixture code did not enter the release build. The binary was not executed. No build or static audit was rerun on main.

## Open gates

**#34 remains OPEN (LOD-02/04, CAC-01, SCH-02).** See the [disk-backed PLE acceptance criteria](../../../modules/loader/README.md#disk-backed-ple-acceptance). Wave 2, a full anonymous shard snapshot, and one correct row do not show restart from authenticated immutable backing, sparse row reads, or bounded shared residency and adaptive I/O under pressure. No original model, upstream reference, physical device, or benchmark ran for this pickup. Original-pack G1 remains failed; no new serving route or scheduler default was enabled.
