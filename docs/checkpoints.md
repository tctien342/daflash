# Checkpoints and owner branches

Clone the integration repository with `gh repo clone tctien342/daflash`.

Use one scoped commit for each feature, phase, or checkpoint. Develop unfinished
work in an `owner/<work>` branch and a separate worktree. Commit the source,
fixtures and documentation together when they describe the same behavior. Record
what ran, what failed and what was not tested. Keep model weights, credentials,
machine details, private receipts and build outputs outside public Git history.
Only integrate an owner branch after its affected tests and independent review.

| Branch | Scope at the first public checkpoint |
| --- | --- |
| `main` | CPU-first integration, PLE fixtures, routed Q5 controls, wire and ledger coverage. No production accelerator, Panel or Responses registration. |
| `owner/cpu-g1-prepared-head` | Exact opt-in diagnostic on its matching historical source baseline. Original comparison failed 0/12. |
| `owner/native-selected-f32` | SM120 QSA source and inert host preparation. No live dispatch. |
| `owner/runtime-mod04` | Reduced second-family and retained install candidate; not a production route. |
| `owner/ops-append-accounting` | Test-only frame/accounting model, no live or durable writer. |
| `owner/public-panel-client` | Standalone client and component fixtures, no served bundle or management listener. |

Linux validation of the integrated checkpoint passed 251 library, 2 CLI, 9
backend inventory, 2 pack, 20 telemetry model and 173 Python tool tests. Seven
library fixtures remained ignored; no new original-model, GPU, or service run
was performed.

## Follow-up checkpoints

- `ca3661e`: seven named Linux reduced FIN and slot regressions passed, with a
  separate non-test library/binary check. No operating-system gate for the
  release route changed.
- `f35f6d0`: the self-contained MOD-04 fixture and existing FIN checks passed
  on the same clean Linux checkout. `cargo test --offline --locked` passed 258
  library and 33 additional Rust tests, with seven existing library ignores.
  All 62 distinct pinned names passed once; non-test lib/bins checked separately.
  The fixture family is not registered for serving.
- `959cc1a`: the Unix held-descriptor append test and the original frame
  accounting test passed in the 14-test telemetry suite on the MOD-04 parent
  plus the exact three-path change. This does not qualify a durable log writer.
- `3678d2e`: a separate three-path Unix fixture reopens the old Active inode
  read-only after exclusive handoff. The clean parent with the patch passed
  all 15 telemetry tests. The 92-byte logical extent and 80-byte complete
  frame prefix do not establish a seal, append authority or recovery.
- `5fa173a`: private slot shutdown joins non-self workers before disposing of
  worker panic payloads. The exact patch on the clean public parent passed
  266 library and 33 additional Rust tests, retaining seven existing library
  ignores; the non-test library and binaries checked separately. No CLI or
  HTTP shutdown contract changed.
