# Wave 1 offline integration receipt

The frozen Wave 1 source cut is integrated, unstaged, on dirty `main` at base `6da79e71b097e9140a8d02927f9201d63a00dd5c`. The 57 paths comprise one aggregate patch (56) and the release-audit documentation hunk (1). This receipt, the progress and acceptance links, and the separately authorized `AGENTS.md` swarm rule are outside that cut.

| Identity | SHA-256 |
| --- | --- |
| `daflash-w1-task27-freeze.tar.gz` | `8af5f086b1233c142f3a474d3066d6d73d3b34092bfc520b1f556e40baf695ba` |
| `ARTIFACTS.sha256` | `ed3a9f85b7edcaeb0cba65aedfa2962d868036652c5cf111ba23c7f8e7949a3d` |
| `cut-manifest.json` | `45025973d635cd470297f2967bfc9989f7e1fa20a9497759fae73fd20a30dbc4` |
| Independent `replay.log` | `840fb766ee0760c2ab66a33e47282aca6d11e7ad6aea33e5a919d21bc2060637` |
| `main-pickup.log` | `c0becfe850b6e5b1b4480a818bf4fad38e1eaac008307a5b090a1d51250d4239` |

The archive is retained at `/local/private-path`; independent logs are in `/local/private-path`. Main matched 57/57 preimages immediately before apply, then 57/57 postimages. Of the 227 cut entries, 226 matched the frozen manifest, including all 57 applied paths. `AGENTS.md`, the only exception among the 227 cut entries at that gate, matched the separately approved digest `b5e420893cc7fb9cb4f585c5d9a5f45c4645d8c828a5165f3e3837b14aa84b8a`. All 184 unrelated tracked or untracked paths checked at apply time were unchanged; the index remained empty.

## Offline checks

- **Reused from the pinned aggregate cut:** root Rust 198 library, 2 CLI and 11 integration tests passed (4 ignored); simulator 4/4; reference logits comparator 15/15; root/simulator format and all-target Clippy passed. One offline Linux-musl release cross-build and static audit passed. Build dependency records exclude the test-only modules and checkpoint fixtures; the binary was not executed.
- **Reused Python supplement:** discovery initially returned one missing-file error in 141 tests. The omitted historical `docs/evidence/g1-20261129/inspect.json` (4,271 bytes; `c02804df176b7515c82f561ca673ae787bb7351a56ca9aec0de9dd05b99be96c`) was supplied unchanged to the test checkout. The previously failing test and all 141 discovery tests then passed. The fixture was removed from that checkout and the source cut was reverified. It is not a patch path.
- **New independent checks:** scratch verified 239 artifact entries, all 227 cut entries and 40 relative file links. The release-audit suite passed 10/10 and the historical-file test passed 1/1 both in scratch and on main. Main `cargo fmt -- --check`, patch whitespace and empty-index checks also passed. The aggregate Rust, simulator, Clippy, cross-build and full discovery runs were not repeated on main.

## Covered slices and limits

The archive's `CONTRACT-TESTS.md` maps each lane to exact test names, commands and receipts. The linked source contracts describe narrower fixture boundaries:

| Contract slices | Offline coverage |
| --- | --- |
| MOD-03, LOD-03/04/05, PRO-01; KER-01/04, DEV-02 | [Generation lease/canary](../../../src/loader/generation/README.md) and [packed Q6_K scalar projection](../../../src/kernels/q6k_projection/README.md). No live reload or ordinary graph dispatch change. |
| SLT-01, SCH-01/03/06; CAC-03/04/05, SLT-03 | [Bounded pending policy](../../../src/scheduler/admission/README.md) and [private checkpoint retention](../../../src/serving/session/retention/README.md). No waiting request, checkpoint lookup or restore on the release Chat path. |
| XFR-02/03/04/05, CAC-01/02; DEV-01/04/05, KER-01 | [Bounded host transfer](../../../src/transport/README.md), [backend inventory](../../../src/backends/README.md) and [static artifact audit](../../../tools/README.md#cpu-release-artifact-audit-dev-01). No device execution, transfer rates or clean-host startup result. |
| DEC-02/03/05, PRO-04; API-03/04/05 | [Verifier fixtures](../../../src/decode/README.md) and a [text-only Messages count candidate](../../../src/wire/provider_count/README.md). No serving speculation, HTTP route, SDK or provider qualification. |
| AUX-01/04, DEC-05, SLT-03; OPS-01/02/03/04, SLT-03/04 | [Tool argument journal](../../../src/tools_media/README.md) and [telemetry/replay fixture](../../../src/telemetry/README.md). No tool execution, public telemetry or safe recovery claim. |

The [bounded admission plan](../../plans/2026-11-29-bounded-chat-admission.md) is still proposed and not enabled; the release keeps `Q=0`. No selector, default, numerical qualification, model run or benchmark was added. [Original-pack G1](../g1-20261129/README.md) remains failed: 0 of 12 comparisons passed. Exact-target G2 and G3 remain separate gates.
