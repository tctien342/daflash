# December 2026 development checkpoint

DaFlash development is paused before the remaining acceptance gates. This is a documentation checkpoint, not a release or a change to the supported command line.

- **Integrated Linux checkpoint:** `5fa173a` plus the documentation follow-up `bff0b88`. The last code-changing checkpoint passed 266 library tests and 33 other Rust tests; seven existing tests remained ignored. The non-test library and binaries checked separately. The preceding simulator checkpoint passed four tests and all 173 Python tool tests.
- **CPU and model assets:** The original 12-row comparison failed all 12 rows under the frozen tolerances. No successful original model or Chat run is claimed. The next generated-only hidden-state reference remains unrun. The managed PLE tests use generated fixtures; ordinary serving remains snapshot-only.
- **Runtime:** Reduced Linux FIN, four-live-slot reuse, second-family checkpoint and Basalt verifier coverage are retained. The slot shutdown change does not wire cooperative CLI shutdown. A separate Linux signal-to-latch fixture did not exercise DaFlash serving.
- **Native:** Scalar device fixtures and reduced routed Q5 controls are retained. Grouped projection and selected QSA have partial host, compile or numerical-reference evidence, not qualified adaptive serving. Driver, allocation ownership, device execution, reinitialization and same-profile fallback remain open.
- **Public API and operations:** Ordinary serving remains scalar CPU and Chat-only. Responses count, Panel, and the one-ledger collector remain fixture-scoped. No production management listener, live gauge, durable log writer, or performance result is claimed.

Start with the [checkpoint history](checkpoints.md) and [release acceptance matrix](acceptance.md). The acceptance matrix distinguishes retained evidence from the dependencies needed to qualify each route.
