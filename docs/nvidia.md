# NVIDIA development host

Use a separate worktree and a private target directory for each owner. Run CPU
fixtures offline before requesting a device run. Record the exact model,
backend, kernel binary, test command and environment used for any result.

Device runs require the operator's permission and a shared foreground lease
for the entire test and cleanup. Inspect resources read-only before starting.
A successful compilation or device probe does not qualify a serving route.

Development does not authorize service changes, shared cache evictions,
benchmarks or access to another operator's model. See [benchmarking](benchmark.md).
