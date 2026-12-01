# Working on DaFlash

Use English for repository content, including specifications, code comments, skills, examples, tool output and commit messages. Use Vietnamese when communicating with the project owner.

## Keep the goal active

A failed check stops the affected run, not the project goal. Record what failed, investigate it using the access already granted, and continue work that does not depend on it. Do not pause the goal merely because a trial ended or an agent handed work back. Wait only when no actionable work remains and a named job will report back. If progress genuinely requires an external decision, state the exact blocker, what you tried and what would unblock it. Never bypass a failed gate or mark an unfinished goal complete.

## Before editing

1. Read the [project overview](README.md), [module index](modules/README.md) and the README for the directory you own. Find the contract ID, its callers and existing fixtures.
2. State which files you own, your assumptions, the acceptance criteria and the smallest check that would establish success. Resolve ambiguities that would change user-visible behavior before changing the contract.
3. Check `git status --short --branch` and `git worktree list`. Assign one writer to each group of files. For parallel tasks, use separate branches and worktrees and assign shared interfaces to one integrator. Worktrees isolate edits, host leases coordinate machine access, and benchmark reservations identify who owns a measurement.

## Agent roles and dispatch

In a swarm, the coordinator coordinates rather than implements and actively regroups work around the current bottleneck. Assigned agents implement and test their slices, with one accountable owner and one writer per file scope. Independent QA checks each slice as it arrives. Lead handoffs with verified results and decisions that need an owner. Existing authorization and escalation rules still apply.

At every handoff or blocker, proactively reassign available agents along the critical path: split ready implementation, test and evidence work instead of waiting for a whole batch, and balance useful parallelism against duplicated work, file conflicts and infrastructure limits.

Manage the agent tree with the `hc` CLI. Each managed terminal runs an interactive `pig` session. Select the provider, model and reasoning effort inside PiG. OpenCode supplies the worker model through PiG's `opencode-go` provider.

| Role | PiG provider / model | Thinking | Responsibility |
|---|---|---|---|
| Main coordinator | `openai-codex/gpt-6.2-astra` | `xhigh` | Own the overall result. Assign active modules and file scopes, resolve cross-module decisions and verify integration. May delegate scoped work directly to workers. |
| Module owner | `openai-codex/gpt-6.2-sol` | `xhigh` | Own the assigned module's contracts, implementation and acceptance tests. May assign disjoint pieces to workers. Review their diffs and evidence before handing the module back to the coordinator. |
| Implementation worker | `opencode-go/deepseek-v4.1-flash` | `max` | Implement or test the assigned slice for one parent, either the coordinator or a module owner. Report results or blockers to that parent. Workers are leaves in the agent tree. |

Activate owners for the modules touched by the task. Each active module has one accountable owner, and each file set has one writer at a time. A coordinator-assigned worker editing an active module needs a scope agreed with its owner. For a cross-module change, the affected owners agree on inputs, outputs and a shared acceptance case before coding. The coordinator names one writer for the shared interface and runs the integration check after both sides land.

### Run a task through hc

1. Start the coordinator inside an `hc` terminal. Launch each child from its parent's terminal with `hc run --bg`. Give it a unique short name, an explicit worktree and a task label. The brief identifies the parent terminal, contract IDs, writable paths, expected result, acceptance command and any existing evidence or lease. Pass the parent's `HC_TERMINAL_ID` in the brief.
2. Pin the role's provider, model and effort explicitly. Use `pig --list-models` to inspect available routes. If the requested route or effort is unavailable, report the mismatch to the parent before substituting a model or lowering effort.
3. Keep the terminal address from the launch receipt. Use `hc wait` for progress, `hc get` for state, `hc read` for diagnostics and `hc send` to steer the existing session. After a disconnect or timeout, locate the original terminal by address or task label before launching a replacement. An idle terminal at turn zero has not completed the task. If turn reporting is unavailable, require an explicit child handoff and inspect its output.
4. The child reports its changed paths, contract IDs, commands and results, outstanding work and any live reservation back to its parent with `hc send`. The parent checks the diff and evidence, reusing valid receipts. Preserve the handoff, then close and remove only the terminals the parent started. Authorization for commits, GPU use and production changes follows the existing project rules.

For example, from a coordinator or module-owner terminal, set `DAFLASH_WORKTREE` to the assigned worktree and `DAFLASH_TASK` to the task ID. Use a unique terminal name for each live assignment. This example gives the worker one read-only contract check.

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

- Trace each behavioral change from the diff hunk to a module README contract ID, an observable test and its evidence. For new behavior, add or update the ID and fixture in the same change. IDs survive file renames. Supporting code follows the ID of the behavior that calls it. Specify relevant success paths, errors and side effects so traceability survives formatting and line-number changes.
- Give each piece of mutable state one writer. Before adding concurrency or FFI, document buffer ownership, lifetime, fence or epoch, and publication order. At each `unsafe` block, explain the safety conditions and who enforces them. Use a profile or trace to locate repeated work on the hot path before adding a cache or fusing operations.
- Prefer straightforward Rust, enums and explicit ownership. Introduce a separate crate, plugin or trait when a lifetime boundary, ABI or second implementation warrants it. Keep the diff focused, reuse existing representations and use the standard library where it meets the requirement.
- Give each source directory a README covering purpose, entry points, dependencies, inputs and outputs, state and side effects, errors and verification. When a cross-module contract changes, update affected callers and fixtures. Specify new behavior before merging it.
- Find files with `fd` or `rg --files`, locate terms or IDs with `rg`, and read the relevant section. Check existing receipts before starting another run. Use the [benchmark skill](.agents/skills/daflash-bench/SKILL.md) to collect or compare measurements.
- For shared machines, follow the [NVIDIA skill](.agents/skills/daflash-nvidia/SKILL.md) within the task's authorization. A lease coordinates participating processes. The operator controls maintenance windows and production traffic.

## Verification and handoff

Choose the appropriate [acceptance milestone](docs/design.md). For the simulator, run `cargo fmt --manifest-path sim/Cargo.toml -- --check`, `cargo clippy --offline --locked --manifest-path sim/Cargo.toml --all-targets -- -D warnings` and the tests. For tools, run `python3 -B -m unittest discover -s tools -p 'test_*.py'`. Record commands, results, revision or dirty-worktree fingerprint, measurement limits and outstanding work. Mac fixtures cover logic. CUDA and Vulkan paths, model accuracy and throughput require evidence from the corresponding devices.

## Commits

Use Conventional Commits with the form `type(scope): specific change`. Choose the module or directory as the scope. Keep each commit to one logical change, including its specification, fixture and affected README. Explain the problem, the decision and the behavior callers will observe. Include `Spec:` and `Test:` trailers. For a breaking public contract change, add `!` to the header and describe migration in a `BREAKING CHANGE:` trailer. Create commits only when the task authorizes them.

```text
fix(transport): coalesce in-flight expert loads

Two slots can request the same expert before DMA completes. Attach the
second slot to the existing fence so only one transfer uses PCIe. If the
first slot cancels, the remaining slot receives the page when the fence signals.

Spec: XFR-04
Test: cargo test --offline --locked --manifest-path sim/Cargo.toml residency_is_per_device (passed)
```

The [commit hook](.githooks/README.md) checks the header, body and two required trailers. The author verifies their contents and the test results. At handoff, identify the owner of any open lease or evidence reservation, files being edited, and where work should resume, especially after an SSH disconnect.
