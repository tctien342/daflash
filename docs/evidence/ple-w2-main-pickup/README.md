# Disk-backed PLE: unstaged pickup on main (#74)

Evidence page for the 40-path pickup recorded in PROGRESS.md. Documentation only:
this page records what is in the working tree and what was actually verified. It
does not qualify a route, a default or a device.

The page itself was written under a separate documentation authority (#78) after
the pickup had been verified, and adds no source.

## What was picked up

The pinned #67 delta was applied **once, unstaged**, to a dirty main worktree with
`git apply -p1 --whitespace=error-all`. No `--3way`, no `--index`, no staging, no
commit, no reset, no rebase.

| property | value |
|---|---|
| delta paths | 40 — **8 existing files replaced, 32 new files added** |
| staging | none; index empty before and after |
| `HEAD` | `6da79e71b097e9140a8d02927f9201d63a00dd5c`, unchanged |
| patch | `d03d94c661650e319b9f66f927ab01143ea46927737062a0465b48ca9475c02d` |
| delta JSON | `89713c3c5707888e7e6c78a4275481ac0c19ee32bb05de832c479bdb38d15d61` |
| pickup manifest | `ef54ef59e2a20ef060412d709895e8bd00fb51020f64482e1acf0897b7ab7950` |
| candidate `SHA256SUMS` | `10eb301e3fcd41fbd1c6e38ae62efc9b2eca07943bac67c6fa35d3985cce6f27` |
| pickup receipt | `/local/private-path` `eff8bc2edeb18309ef0adc7051770411a41c66e4c95dd453511ef7fefd810410` |

The receipt outside the repository carries the actual 40-path list with post modes
and SHA-256 values, the pre- and post-gate reports, and the before/after worktree
inventories.

## Evidence basis

Two independent lines, not merely three identical post-delta trees:

1. **Independent scratch replay (#73).** The eight preimages were copied from the
   live main worktree, hashed, and the pinned patch was applied in scratch. All 40
   postimages matched by hash **and** mode; reverse application restored 8/8
   preimages and removed 32/32 added files. The patch's path set equalled the
   delta's 40 paths exactly, with no deletions and no symlink-mode entries.
2. **Measured aggregate source (#68).** Receipt
   `5bb7cb1f8af88c4336be0207234783bd7eb531b4216a953de89c0e11c45528ca`, manifest
   `c54d2ce4c9edf65ea7776cc0285e1836f17c0544d70dfd4208e46669fbb6dc0c`. The
   candidate it measured is the same manifest and patch quoted above.

The 4 "replaced" rows inside the 40 are `docs/evidence/disk-ple-qa/README.md`,
`tools/ple_qa.py`, `tools/ple_qa_trace.py` and `tools/test_ple_qa.py`. Every other
protected document, the 246 non-delta pinned paths, the three
`.agents/skills/*/README.md` symlinks and the separately pinned Wave 2 evidence
README were re-measured after the write and were unchanged.

## Checks rerun on main after the byte gate

| check | command shape | result |
|---|---|---|
| hardened PLE Python | `python3.12 -B -m unittest discover -s tools -p 'test_ple_qa.py'` with an isolated `TMPDIR` | 10/10 OK |
| reduced exact restart parent | `cargo test --offline --locked ple_restart_authenticated_reduced_graph_commits` with an isolated `CARGO_TARGET_DIR` and `CARGO_BUILD_JOBS=1` | `cpu::ple_source_tests::restart::ple_restart_authenticated_reduced_graph_commits ... ok`, 1 passed / 242 filtered |

No aggregate suite was rerun on main, no model was loaded, no benchmark ledger was
used, and no build output was written into the repository.

## What the reduced evidence does and does not cover

* It covers the **same-generation route**: a demand returns verified buffered
  bytes and the lease survives through the consumer event, including cancellation,
  retirement and the last-consumer boundary.
* The **cap is a logical buffer-byte cap**. It is not RSS, address space,
  allocator overhead, metadata, reclaimable file pages or device residency, and it
  is not a physical pin or DMA guarantee.
* There was **no target run and no default switch**. Chat admission remains
  immediate (`Q=0`); no selector, route or feature default changed.

## Still open

**Disk-backed PLE (#34; LOD-02/04, CAC-01, SCH-02) remains OPEN:**

* production restart across the supported layouts, with authenticated backing that
  survives it;
* a safe immutable route from the packed backing rather than a test-only seam;
* real target evidence for residency, immutable-byte handling and performance.

The [loader acceptance criteria](../../../modules/loader/README.md#disk-backed-ple-acceptance)
still require authenticated backing that survives restart, sparse demand reads and
bounded shared residency. The [API-07 specification](../../../modules/protocols/README.md)
(operator Panel apply at safe runtime boundaries) is outside this pickup and was
not exercised.

## Not claimed

* No Panel pickup, no UI, YAML or wire change; API-07 remains open.
* The #49 and #69 annexes are **not** released by this pickup and are not release
  input for it.
* No claim about physical G1, GPU or target hardware. Original-pack G1 remains
  failed as recorded elsewhere in PROGRESS.md.
* No weights, tensors or activation dumps are attached to this page.

## Counts

The module READMEs define **67 contract IDs** (LOD, CAC, API, SCH, SLT, DEC, MOD,
PRO, KER, DEV, XFR, AUX, OPS). The benchmark protocol separately defines **5 BEN
rules** (BEN-01..BEN-05). A contract ID is a specification an implementation must
satisfy; a BEN rule governs how a measurement is reserved and recorded. Neither
count is a count of satisfied contracts, and no BEN rule was exercised here.
