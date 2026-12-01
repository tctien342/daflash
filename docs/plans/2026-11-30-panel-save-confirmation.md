# Panel: failed save confirmation must not allow automatic reload

**Scope:** API-07, PNL-02/03 client component only. Normal serving and the management listener are unchanged. `t4v` is sole writer for the isolated candidate; `t15` owns independent review and acceptance ledgers.

## Reproduction

Use the exact failed-confirmation receiver and retained TAP (private development receipt). The only fixture delta over the accepted 14-leaf C-D overlay is `web/panel/tests/dom.test.mjs`, SHA-256 `9c4aa56ab01d27af9a51c0269c36b35f6e3029f7e87501c4c04763909cd9d7fc`. Its client `web/panel/panel.js` is `b2ce687aab5745661f73bf0e6d32d0d66abdb717e70524ec29369199fa468dc5`. The named check ran one test, failed, and exited 1; the combined suite did not run. It observed a valid skipped receipt, the save's own GET returning 503, then a separate manual Refresh rendering a new revision and incorrectly auto-navigating. Only one POST was sent in that run. Preserve the red receiver and earlier positive and negative C-D artifacts.

## Isolated correction

1. Create a fresh receiver from the exact 14 red postimages. Edit only `web/panel/panel.js`, and only add coverage to `web/panel/tests/dom.test.mjs` for an operator starting a distinct later save. Preserve the original failure assertions and the clean-history C-D success case. If the smallest implementation requires changing transport, auth lifecycle, receipt semantics or the explicit-recovery policy, report the dependency without making that change.
2. Let the existing status read/render path explicitly tell its caller whether it accepted, normalized and applied a valid status. A resolved promise or HTTP 200 alone is insufficient. While the save's own confirming read is in flight, the existing pending state continues to block navigation; manual Refresh, Discard and poll do not settle it. A failed, malformed, or rejected own read sets a separate in-memory automatic-reload fence before clearing the pending state or reevaluating navigation. Do not keep the busy flag stuck.
3. The failed-confirmation fence lasts for the current loaded document. Ordinary status render/reconciliation, Discard, successful polling and a later save's successful confirmation must not clear it. Keep the existing Save eligibility for an explicitly initiated, distinct new edit. Do not retry the first POST, add a GET retry, persist credentials/drafts/fence, change watch/auth policy, or add a recovery action. This case has a valid receipt; it does not define policy for missing outcomes, lost POSTs or concurrent auth replacement. No revision-string ordering or equality is authority for another attempt.

## Evidence and handoff

- Reuse accepted C-D as the positive comparator in the same composed suite. It must still produce one automatic navigation after a successful own GET in a document with no prior failed confirmation.
- In the named failed-confirmation fixture keep the actual DOM actions, receipt, request identities, 503, manual status render, active hint, one-POST counter and no-navigation assertions. Then submit a distinct valid edit by explicit UI action. Assert the new payload/revision and exactly its one additional POST and own successful GET, status rendered, no unrelated fence and no auto-navigation. Keep fake time deterministic and cleanup out of the asserted receipt.
- Run one named Node focus and, if green, one DOM/static composed check. Preserve exact Node/tool inputs, source/evidence PRE/POST, true exits and counts. On failure report the first failing assertion and do not weaken it. No bundle, served CSP, browser, backend, Runtime/B0, filesystem or live management work. No canonical client intake in this cut.
