# NUMA-aware CPU execution

CPU decode on this model is limited by memory bandwidth: each token streams the active expert, attention and shared weights from DRAM. On a multi-socket host, total bandwidth is the sum of each socket's local bandwidth, and only work that reads its own node's memory reaches it. This page defines how DaFlash places weights and work so that every node streams from local memory in proportion to what it can deliver. A single-socket host is the degenerate case: one node, one pool, no placement step. Contracts: DEV-01 (probe), DEV-02 (CPU backend), CAC-01/CAC-02 (placement and per-socket accounting), SCH-03/SCH-06 (shared budget, topology-keyed tuning).

## Reference host

The NVIDIA guest is the first target, and it is deliberately uneven:

| Node | Cores in the container | Memory | Theoretical bandwidth | Notes |
| --- | --- | --- | --- | --- |
| 0 (socket B) | 0-15 | 2 × 32 GB DDR4-2133: 2 of 4 channels | ≈ 34 GB/s | |
| 1 (socket A) | 16-31 | 4 × 32 GB DDR4-2133: 4 of 4 channels | ≈ 68 GB/s | Both RTX 5060 Ti attach here (CPU affinity 16-31) |

Each channel carries about 17 GB/s (2133 MT/s × 8 B), so the expected split of streamed bytes is about one third on node 0 and two thirds on node 1, about 102 GB/s in total before measurement. The probe replaces these figures. The 87 GiB of weights do not fit on node 0. Nothing in the design may assume symmetric nodes, equal channel counts or a GPU on every node.

## 1. Probe and profile

At startup the backend reads the node list, each node's cores, memory, and the GPU-to-node affinity from sysfs and NVML. Then it runs a short bandwidth probe of about one second: a streaming read with all cores of node *i* over a buffer bound to node *j*, for every pair. The result is a matrix `B[i][j]` in GB/s. The profile is cached, keyed by topology, CPU model, memory configuration and kernel version (SCH-06), and re-probed when that key changes. The probe runs before the listener reports text readiness but does not block counting requests.

## 2. Weight homing

Each weight range gets one home node. The planner assigns homes so that each node's share of the **bytes read per token** is proportional to its local bandwidth `B[i][i]`, subject to the node's memory budget. Expected bytes come from the graph and from routing statistics:

- **Routed experts** are homed whole: gate, up and down of one expert live on one node. Experts are spread so that the expected routed traffic per node matches the bandwidth shares, not the expert count. Start from uniform routing and rebalance from observed routing frequencies at a safe boundary, with hysteresis.
- **Dense tensors** (attention and GDN projections, shared experts, output head) are split by rows across nodes in the same proportion. Each node computes its row block.
- **Small hot tensors** (norms, router, biases, small embeddings) are replicated on every node when the copy is under a fixed budget. The default budget is 1 GiB per node.
- Experts held resident on a GPU still have a host backing for uploads and CPU fallback. That backing is homed on the GPU's node.

## 3. Making the placement real

- **Snapshot (anonymous) mode:** allocate each home's ranges with `mbind(MPOL_BIND)` to that node before copying from the file.
- **mmap mode:** page-cache pages land on the node of the thread that first faults them. Warm-up and first touch of each range run on a thread pinned to its home node, under `set_mempolicy(MPOL_PREFERRED)`. Pages already cached on the wrong node are counted. The planner then chooses, by measurement, between three options: `move_pages` for the mapped range, a node-local anonymous copy of hot ranges within the memory budget, or leaving them where they are. The choice is recorded in the profile.
- Report per-node residency of weight bytes (from `/proc/self/numa_maps`) next to the target split.

## 4. Execution

- **One worker pool per node**, threads pinned to that node's cores. Each pool's scratch, activations and output buffers are allocated on its node.
- A step splits each operator into work items `(tensor, row range)`. Each item runs on the pool of the weights' home node. The input vector is copied to each node that needs it, which costs KB per token. Each node writes its disjoint output rows, followed by one join per operator group.
- For MoE, each selected expert runs on its home node, fused as gate+up → SiLU·mul → down, and each node sums its own experts' weighted outputs. The node partials are then added in a fixed node order.
- **Determinism.** Partitioning by rows never changes the order of accumulation within a row, so a homed run is byte-identical to the serial engine. The cross-node sum of expert partials uses a fixed order. When a node holds several experts, it must reproduce the serial reference's expert order; a different order is a declared numerical change and needs G1 v3 again.
- **Load imbalance.** If one node's queue is empty while the other's is long, an idle node may take work across the interconnect only when the measured remote cost `bytes / B[i][j]` is still lower than the wait. No unbounded stealing.
- **Synchronization.** Use spin barriers within a node, with a bounded spin before falling back to a futex. Keep one cross-node join per fused operator group, not one per matvec.
- **GPU feeding.** A small fixed number of cores on the GPUs' node is reserved for submission, staging and the transfer ring (XFR-05). CPU fallback for a GPU miss runs on the expert's home node.

## 5. Scheduling and budgets

The scheduler reserves cores and bandwidth per node (SCH-03). Vision encoding and other compute-heavy helpers take cores from the node with spare bandwidth and stay off the decode pools' cores. Decode-pool sizes come from the probe: once a node's bandwidth is saturated, more threads on that node add nothing.

## Acceptance

1. Probe table `B[i][j]` on this host, and the derived per-node byte shares.
2. Correctness: a homed multi-node run of the 12-position fixture is byte-identical to the serial engine; the 128-token G1 v3 result is unchanged.
3. Scaling: decode tok/s for 1, 2, 4, 8 and all cores on node 0 alone, on node 1 alone, and on both nodes. Compare against the naive policy (both pools, no homing, pages wherever they are) and an equal 50/50 split. Report achieved GB/s per node against the probe.
4. Single-socket behaviour: forcing one node gives one pool and no placement step.
5. `cargo test --offline --locked` green.
