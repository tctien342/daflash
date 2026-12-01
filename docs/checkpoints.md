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
