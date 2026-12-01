---
name: daflash-bench
description: Identify reusable DaFlash or Basalt benchmark evidence, reserve an exact trial, and compare matched CPU simulations or hardware runs without duplicate collection.
---

# Collect and reuse benchmark evidence

Read the [benchmark protocol](../../../docs/benchmark.md). Define the decision, A/B variable, metric and replicate count. Inspect the original artifacts listed there and compare fingerprints and validity checks. If only one cell is missing, fill in the [manifest](../../../examples/bench.json) for that cell and calculate its key with `python3 tools/bench.py key MANIFEST`.

All agents measuring on the same host use one ledger at the same absolute path. `reserve` returns 10 for an existing receipt, 11 for an in-progress measurement, and 0 when you own the attempt. Keep the token private and attach the key to the evidence. During an NVIDIA window, use the [host skill](../daflash-nvidia/SKILL.md) to hold the physical resource. Use `finish` after validating the measurement and receipt. Use `abort` with a reason if the run fails. After a disconnect, confirm the owner and job state before recovering the specific attempt. Report sample count, noise, committed tok/s, workload coverage and reused measurements.
