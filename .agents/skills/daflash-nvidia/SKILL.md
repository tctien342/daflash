---
name: daflash-nvidia
description: Coordinate DaFlash work on the shared NVIDIA guest, verify live ownership and acquire or recover a foreground GPU or maintenance lease.
---

# Work on the NVIDIA guest

Read the [NVIDIA runbook](../../../docs/nvidia.md) from the DaFlash checkout. Identify CPU or Mac work you can complete before requesting a GPU window. To establish a baseline, use the NvidiaLLM receipt and read-only snapshot described in the runbook. Verify the actual executable and who is using the machine.

When two agents share the host, have each identify their worktree, build directory, write scope and owner ID. Before a GPU benchmark, read the [evidence protocol](../../../docs/benchmark.md). On the same guest, use `python3 tools/host_lease.py status`, then include the live preflight, workload and cleanup in one `run`. If the lease is busy, keep your own worktree, report the holder's ID and continue offline analysis. After an SSH disconnect, reconnect and check the owner, PID and live state. Verify maintenance authorization for the current task before changing services.
