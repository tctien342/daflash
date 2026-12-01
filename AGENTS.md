# Working on DaFlash

Use English for repository content, including specifications, code comments, skills, examples, tool output and commit messages. Use Vietnamese when communicating with the project owner.

## Keep the goal active

A failed check stops the affected run, not the project goal. Record what failed, investigate it using the access already granted, and continue work that does not depend on it. Do not pause the goal merely because a trial ended or an agent handed work back. Wait only when no actionable work remains and a named job will report back. If progress genuinely requires an external decision, state the exact blocker, what you tried and what would unblock it. Never bypass a failed gate or mark an unfinished goal complete.

## Execution policy and owner authority

This section is the current operating policy for DaFlash development. It supersedes project-internal one-use test grants, expiring launch windows, per-command approval chains, duplicate custody reviews and blanket no-retry rules in historical briefs and plans. Apply platform approval requirements and the user's actual resource restrictions.

- Scope owners can edit, compile, run focused CPU tests, fix failures, retry after diagnosis and integrate accepted code within their assigned paths and existing authority. A failed test returns to the responsible implementer. Routine repairs and reruns proceed without another source freeze or project-owner approval.
- Use one focused check for the changed behavior and one integration check for the resulting slice. Reuse matching prior evidence. Review semantic changes at the slice boundary. Small fixture fixes can be reviewed together with their passing result. Seek advisor input for a concrete unresolved decision.
- Use the installed working toolchain and ordinary build diagnostics. Investigate compiler provenance or include closure when there is an actual mismatch or security requirement. Hash the final candidate and reference used in numerical comparisons. A short handoff records changed paths, command, result and remaining issue. Reuse that record for status instead of making new sealed packets for each step.
- Preserve one writer per file scope and the shared-host lease for resource-heavy or device work. Standard lock acquisition and the foreground process lifetime establish exclusion. An unavailable secondary observation such as a matching /proc/locks entry triggers diagnosis of that observation. It is not an extra prerequisite to a local fixture.
- Budget model runs using the actual storage path, allocation peak and effective cgroup limits. Scope owners may correct stale fixed headroom assumptions using current measurements. Account for memory.high pressure and memory.max explicitly. Use the authorized the application guest-scoped cache reclaim when needed and recheck before launch. Report uncertainty that genuinely prevents a safe run.
- Prioritize a working QFN eval and the first real Chat request. Build a tested candidate, reuse the existing G1 references and frozen comparison thresholds, run the authorized comparison and inspect its numerical result. Subsequent fixes and model runs stay within the user's granted model-run scope. Escalate only a new resource action, public contract decision or real permission boundary.
- Continue Panel, telemetry, PLE and device work in parallel through the persistent scope owners. Integrate ready code promptly and track partial qualification accurately.

## Before editing

1. Read the [project overview](README.md), [module index](modules/README.md) and the README for the directory you own. Find the contract ID, its callers and existing fixtures.
2. State which files you own, your assumptions, the acceptance criteria and the smallest check that would establish success. Resolve ambiguities that would change user-visible behavior before changing the contract.
3. Check `git status --short --branch` and `git worktree list`. Assign one writer to each group of files. For parallel tasks, use separate branches and worktrees and assign shared interfaces to one integrator. Worktrees isolate edits, host leases coordinate machine access, and benchmark reservations identify who owns a measurement.

## Agent roles and dispatch

Use interactive PiG sessions managed through `hc`. Pin the provider, model and effort by role. OpenCode is the provider inside PiG.

| Role | Model and effort | Decision authority |
| --- | --- | --- |
| Project owner | `openai-codex/gpt-6.2-sol`, xhigh, with the PiG Astra high advisor | Own the project goal, priorities, scope boundaries and final integration. Consult the advisor for design tradeoffs or unresolved cross-scope decisions. |
| Scope owner | `openai-codex/gpt-6.2-sol`, xhigh | Keep a fixed owner and terminal per assigned scope across milestones. Decide implementation, testing, retries and integration within existing contracts and grants. Spawn workers, review their evidence, assign independent QA and accept completed slices. |
| Scope worker | `opencode-go/deepseek-v4.1-flash`, max | Implement or verify one bounded assignment. Report to the scope owner. Retire after handoff. |
| Owner helper | `opencode-go/deepseek-v4.1-flash`, max | Report directly to the project owner. Consolidate status, track dependencies and receipts, and perform explicitly assigned coordination support. |

Each scope owner may launch any number of workers, and the project owner may launch any number of owner helpers concurrently. These counts have no fixed per-owner or project-wide cap and require no approval based on count alone. Size each group to the ready work and available host resources. Each worker or helper reports to its assigned parent.

Maintain a compact roster of scope, owner terminal, writable paths and current dependencies. Adjacent owners settle compatible interface details directly and name one writer and a shared acceptance test. Escalate a changed public contract, conflicting priorities or a required new grant to the project owner with a recommendation. Route routine worker questions, approvals within existing authority and test results to their scope owner. Send parent updates when an integration milestone is accepted, a decision exceeds the scope owner's authority, a dependency blocks another scope, or a resource incident needs attention. Consolidate routine progress, individual test outcomes, worker turnover and recoverable failures in one scope status note for the parent or helper to read on demand. Each update states the result or blocker, its impact and the requested decision if any. Send one notice per unresolved issue and update it when its state changes. Workers still deliver one completion or blocker handoff to their scope owner. The helper consolidates the owners' notes for project-level status. Existing host grants, leases and commit rules apply throughout.

### Run a task through hc

1. The project owner starts or reuses the fixed scope owners and assigns the helper. Scope owners launch disposable workers with `hc run --bg` in disjoint worktrees. Name the role, scope, parent terminal, contract, writable files, existing evidence and acceptance check. Point historical worktrees to the coordinator's current AGENTS.md.
2. Confirm the requested route and effort in PiG. Workers and helpers are leaves. Keep implementation and independent QA with different people or agents.
3. Deliver handoffs via `hc send` to the actual parent address. Include changed paths, checks, remaining issues and resource ownership. Use `hc get`, `hc read` and `hc wait` to recover status. Checkpoint fixed owners across context changes and retain their authority and roster identity.
4. At migration, let active writers hand off at a safe boundary. Assign further work through the new tree. The responsible parent preserves the handoff and verifies that work, child processes and reservations have drained before using `hc kill` on a live finished worker and `hc rm` on its terminal. Clean up retired helpers and legacy agents the same way. Preserve fixed scope owners between assignments, worktrees and evidence. A terminal marked done can still own active responsibilities.

For example, from a scope-owner terminal, set `DAFLASH_WORKTREE` to the assigned worktree and `DAFLASH_TASK` to the task ID. Use a unique terminal name for each live assignment. This example gives the worker one read-only contract check.

```sh
: "${HC_TERMINAL_ID:?Run inside the parent hc terminal}"
: "${DAFLASH_WORKTREE:?Set the assigned worktree}" "${DAFLASH_TASK:?Set the task ID}"
hc run --bg --no-notify --name transfer-check --cwd "$DAFLASH_WORKTREE" \
  --label "task=$DAFLASH_TASK" -- pig \
  --provider opencode-go --model deepseek-v4.1-flash --thinking max \
  "Check XFR-04 against the simulator's single-flight fixture. Read-only. Send the covered case and any gap to parent $HC_TERMINAL_ID using hc send."
hc wait transfer-check --timeout 60
hc get transfer-check --json
```

## From specification to code

- Document behavioral changes in the owning module contract and verify them through a focused test or an appropriate existing check. Keep the contract and code consistent.
- Give each piece of mutable state one writer. Before adding concurrency or FFI, document buffer ownership, lifetime, fence or epoch, and publication order. At each `unsafe` block, explain the safety conditions and who enforces them. Use a profile or trace to locate repeated work on the hot path before adding a cache or fusing operations.
- Prefer straightforward Rust, enums and explicit ownership. Introduce a separate crate, plugin or trait when a lifetime boundary, ABI or second implementation warrants it. Keep the diff focused, reuse existing representations and use the standard library where it meets the requirement.
- Give each source directory a README covering purpose, entry points, dependencies, inputs and outputs, state and side effects, errors and verification. When a cross-module contract changes, update affected callers and fixtures. Specify new behavior before merging it.
- Find files with `fd` or `rg --files`, locate terms or IDs with `rg`, and read the relevant section. Check existing receipts before starting another run. Use the [benchmark skill](.agents/skills/daflash-bench/SKILL.md) to collect or compare measurements.
- For shared machines, follow the [NVIDIA skill](.agents/skills/daflash-nvidia/SKILL.md) within the task's authorization. A lease coordinates participating processes. The operator controls maintenance windows and production traffic.

## Verification and handoff

Choose the appropriate [acceptance milestone](docs/design.md). For the simulator, run `cargo fmt --manifest-path sim/Cargo.toml -- --check`, `cargo clippy --offline --locked --manifest-path sim/Cargo.toml --all-targets -- -D warnings` and the tests. For tools, run `python3 -B -m unittest discover -s tools -p 'test_*.py'`. Record commands, results, revision or dirty-worktree fingerprint, measurement limits and outstanding work. Mac fixtures cover logic. CUDA and Vulkan paths, model accuracy and throughput require evidence from the corresponding devices.

## Commits

Use Conventional Commits with the form `type(scope): specific change`. Choose the module or directory as the scope. Keep each commit to one logical change, including its specification, fixture and affected README. Explain the problem, the decision and the behavior callers will observe. Include `Spec:` and `Test:` trailers. For a breaking public contract change, add `!` to the header and describe migration in a `BREAKING CHANGE:` trailer. Use the [checkpoint workflow](docs/checkpoints.md) for phase commits and owner branches in the integration repository.

```text
fix(transport): coalesce in-flight expert loads

Two slots can request the same expert before DMA completes. Attach the
second slot to the existing fence so only one transfer uses PCIe. If the
first slot cancels, the remaining slot receives the page when the fence signals.

Spec: XFR-04
Test: cargo test --offline --locked --manifest-path sim/Cargo.toml residency_is_per_device (passed)
```

The [commit hook](.githooks/README.md) checks the header, body and two required trailers. The author verifies their contents and the test results. At handoff, identify the owner of any open lease or evidence reservation, files being edited, and where work should resume, especially after an SSH disconnect.
